"""Append-only, content-addressed run checkpoints for mounted storage.

Each generation is a small manifest. Unchanged files reuse immutable blobs,
so publishing after every cell copies only newly committed content to Drive.
Restore checks every checksum before accepting a generation. A damaged newest
generation cannot silently replace an older valid one.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

from .identity import _canonical, load_manifest, sha256_file
from .store import attempts_for_key, expected_cell_keys, rebuild_scores_jsonl


SNAPSHOT_MARKER = "snapshot.json"
_VERIFIED_BLOBS: dict[Path, tuple[int, int]] = {}
_SOURCE_METADATA_CACHE: dict[Path, tuple[int, int, int, dict[str, Any]]] = {}
_BLOB_CHOICES: dict[tuple[Path, str, int], Path] = {}


def _included_files(run_dir: Path) -> list[Path]:
    files: list[Path] = []
    excluded_dirs = {"cache", ".cache", "__pycache__", "gates_scratch", ".ipynb_checkpoints"}
    for root, directories, filenames in os.walk(run_dir):
        directories[:] = [
            name for name in sorted(directories)
            if name not in excluded_dirs and not name.endswith(".incomplete")
            and not (Path(root) / name).is_symlink()
        ]
        for name in sorted(filenames):
            if name in {".run.lock", "scores.jsonl"} or name.endswith((".incomplete", ".log", ".tmp")):
                continue
            path = Path(root) / name
            if path.is_file():
                files.append(path)
    return files


def _metadata(path: Path) -> dict[str, Any]:
    return {"sha256": sha256_file(path), "size": path.stat().st_size}


def _source_metadata(path: Path) -> dict[str, Any]:
    """Avoid rehashing immutable local source files at every cell checkpoint.

    A changed size or modification/change timestamp invalidates this local
    process cache. Restore always performs independent full checksum checks.
    """
    stat = path.stat()
    signature = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    previous = _SOURCE_METADATA_CACHE.get(path)
    if previous is not None and previous[:3] == signature:
        return previous[3]
    value = _metadata(path)
    _SOURCE_METADATA_CACHE[path] = (*signature, value)
    return value


def _safe_relative(name: str) -> Path:
    if not isinstance(name, str) or not name or "\\" in name or ":" in name:
        raise ValueError(f"unsafe snapshot path: {name!r}")
    pure = PurePosixPath(name)
    if (
        pure.is_absolute() or not pure.parts or name != pure.as_posix()
        or any(part in ("", ".", "..") or part.endswith((" ", ".")) for part in pure.parts)
    ):
        raise ValueError(f"unsafe snapshot path: {name!r}")
    path = Path(*pure.parts)
    if path.is_reserved():
        raise ValueError(f"unsafe snapshot path: {name!r}")
    return path


def _valid_manifest_content(content: bytes, run_id: str) -> None:
    manifest = json.loads(content)
    if not isinstance(manifest, dict) or manifest.get("run_id") != run_id:
        raise ValueError("snapshot manifest run ID mismatch")
    contract = manifest.get("contract")
    if not isinstance(contract, dict):
        raise ValueError("snapshot manifest contract missing")
    if hashlib.sha256(_canonical(contract)).hexdigest()[:20] != run_id:
        raise ValueError("snapshot manifest fingerprint mismatch")
    if hashlib.sha256(_canonical(manifest.get("splits"))).hexdigest() != contract.get("splits_sha256"):
        raise ValueError("snapshot manifest split mismatch")


def _blob_for(generation: Path, meta: dict[str, Any]) -> Path:
    rel = _safe_relative(meta.get("blob"))
    if rel.parts[0] != "blobs":
        raise ValueError(f"blob outside blob store: {rel}")
    run_root = generation.parent.parent
    path = run_root / rel
    if path.is_symlink() or run_root.resolve() not in path.resolve().parents:
        raise ValueError(f"unsafe blob reference: {path}")
    return path


def verify_generation(
    generation: Path, expected_run_id: str | None = None, *, full: bool = True,
) -> dict[str, Any]:
    """Verify a generation, including every blob hash by default.

    ``full=False`` is used only while publishing: all new blobs were just
    hashed, and existing blobs were hashed once in this process. Restore and
    generation selection always use full verification.
    """
    generation = Path(generation)
    with (generation / SNAPSHOT_MARKER).open("r", encoding="utf-8") as stream:
        marker = json.load(stream)
    if not isinstance(marker, dict):
        raise ValueError(f"invalid snapshot marker: {generation}")
    version = marker.get("schema_version")
    if version not in (1, 2) or not isinstance(marker.get("files"), dict):
        raise ValueError(f"invalid snapshot marker: {generation}")
    if expected_run_id is not None and marker.get("run_id") != expected_run_id:
        raise ValueError(f"wrong snapshot run ID: {generation}")
    declared = set(marker["files"])
    actual = {path.relative_to(generation).as_posix() for path in generation.rglob("*") if path.is_file()} - {SNAPSHOT_MARKER}
    if (version == 1 and declared != actual) or (version == 2 and actual):
        raise ValueError(f"snapshot artifact set mismatch: {generation}")
    if "run_manifest.json" not in declared:
        raise ValueError(f"snapshot manifest not declared: {generation}")
    for name, meta in marker["files"].items():
        rel = _safe_relative(name)
        if not isinstance(meta, dict) or not isinstance(meta.get("sha256"), str) or len(meta["sha256"]) != 64:
            raise ValueError(f"invalid snapshot checksum metadata: {name}")
        if not isinstance(meta.get("size"), int) or meta["size"] < 0:
            raise ValueError(f"invalid snapshot size metadata: {name}")
        path = generation / rel if version == 1 else _blob_for(generation, meta)
        if full:
            valid = _metadata(path) == {"sha256": meta["sha256"], "size": meta["size"]}
        else:
            valid = path.stat().st_size == meta["size"]
        if not valid:
            raise ValueError(f"snapshot checksum mismatch: {path}")
    if version == 1:
        manifest = load_manifest(generation)
        if manifest["run_id"] != marker["run_id"]:
            raise ValueError(f"snapshot manifest run ID mismatch: {generation}")
    else:
        manifest_blob = _blob_for(generation, marker["files"]["run_manifest.json"])
        _valid_manifest_content(manifest_blob.read_bytes(), marker["run_id"])
    return marker


def _reuse_or_copy_blob(source: Path, meta: dict[str, Any], run_root: Path, replica: int) -> str:
    """Keep two independent immutable copies; adjacent generations alternate.

    Both replicas are uploaded only once per unique content. The second copy
    protects older generations when one shared blob later becomes damaged.
    """
    digest = meta["sha256"]
    blob_dir = run_root / "blobs" / digest[:2]
    blob_dir.mkdir(parents=True, exist_ok=True)
    selected: Path | None = None
    for bank in (0, 1):
        chosen: Path | None = None
        cache_key = (run_root, digest, bank)
        cached_choice = _BLOB_CHOICES.get(cache_key)
        candidates = ([cached_choice] if cached_choice is not None else
                      sorted(blob_dir.glob(f"{digest}_r{bank}_*")))
        for candidate in candidates:
            if candidate.name.endswith(".incomplete") or not candidate.is_file() or candidate.is_symlink():
                continue
            stat = candidate.stat()
            remembered = _VERIFIED_BLOBS.get(candidate)
            if remembered == (stat.st_size, stat.st_mtime_ns) or _metadata(candidate) == meta:
                if stat.st_size == meta["size"]:
                    _VERIFIED_BLOBS[candidate] = (stat.st_size, stat.st_mtime_ns)
                    chosen = candidate
                    break
        if chosen is None and cached_choice is not None:
            # The remembered blob was removed or changed; search older copies
            # before uploading a replacement.
            for candidate in sorted(blob_dir.glob(f"{digest}_r{bank}_*")):
                if candidate == cached_choice or candidate.name.endswith(".incomplete"):
                    continue
                if candidate.is_file() and not candidate.is_symlink() and _metadata(candidate) == meta:
                    chosen = candidate
                    break
        if chosen is None:
            suffix = uuid.uuid4().hex
            temporary = blob_dir / f".{digest}_r{bank}_{suffix}.incomplete"
            chosen = blob_dir / f"{digest}_r{bank}_{suffix}"
            shutil.copyfile(source, temporary)
            if _metadata(temporary) != meta:
                raise RuntimeError(f"source changed during snapshot copy: {source}")
            temporary.rename(chosen)
            if _metadata(chosen) != meta:
                raise RuntimeError(f"snapshot blob changed after publish: {chosen}")
            stat = chosen.stat()
            _VERIFIED_BLOBS[chosen] = (stat.st_size, stat.st_mtime_ns)
        _BLOB_CHOICES[cache_key] = chosen
        if bank == replica:
            selected = chosen
    assert selected is not None
    return selected.relative_to(run_root).as_posix()


def publish_snapshot(run_dir: Path, snapshot_root: Path) -> Path:
    """Publish an immutable generation, copying only unseen file contents."""
    run_dir = Path(run_dir).resolve()
    snapshot_root = Path(snapshot_root).resolve()
    if snapshot_root == run_dir or run_dir in snapshot_root.parents:
        raise ValueError("snapshot_root must be outside run_dir")
    manifest = load_manifest(run_dir)
    run_root = snapshot_root / manifest["run_id"]
    if run_root == run_dir or run_root in run_dir.parents or run_dir in run_root.parents:
        raise ValueError("snapshot run storage must not overlap run_dir")
    # A committed attempt with a broken checksum blocks a new checkpoint.
    for key in expected_cell_keys(manifest):
        _rows, bad = attempts_for_key(run_dir, key, manifest["run_id"])
        if any(not item.split(":", 1)[0].endswith(".incomplete") for item in bad):
            raise ValueError(f"run has damaged attempts: {bad[:3]}")
    generation_root = run_root / "generations"
    generation_root.mkdir(parents=True, exist_ok=True)
    replica = sum(path.is_dir() for path in generation_root.glob("generation_*")) % 2
    suffix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid.uuid4().hex[:8]
    staging = generation_root / f".staging_{suffix}"
    target = generation_root / f"generation_{suffix}"
    staging.mkdir()
    files: dict[str, Any] = {}
    for source in _included_files(run_dir):
        rel = source.relative_to(run_dir)
        if source.is_symlink():
            raise ValueError(f"snapshot source is symlink: {source}")
        meta = _source_metadata(source)
        files[rel.as_posix()] = {**meta, "blob": _reuse_or_copy_blob(source, meta, run_root, replica)}
    marker = {
        "schema_version": 2, "run_id": manifest["run_id"],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "files": files,
    }
    with (staging / SNAPSHOT_MARKER).open("x", encoding="utf-8") as stream:
        json.dump(marker, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    marker_meta = _metadata(staging / SNAPSHOT_MARKER)
    verify_generation(staging, manifest["run_id"], full=False)
    staging.rename(target)
    if _metadata(target / SNAPSHOT_MARKER) != marker_meta:
        raise RuntimeError(f"snapshot marker changed after publish: {target}")
    verify_generation(target, manifest["run_id"], full=False)
    return target


def latest_valid_generation(snapshot_root: Path, run_id: str) -> Path:
    root = Path(snapshot_root) / run_id / "generations"
    if not root.is_dir():
        raise FileNotFoundError(root)
    for path in sorted(root.glob("generation_*"), reverse=True):
        if not path.is_dir():
            continue
        try:
            verify_generation(path, run_id)
            return path
        except (OSError, ValueError, json.JSONDecodeError, KeyError):
            continue
    raise FileNotFoundError(f"no valid snapshot generation for run {run_id}")


def restore_snapshot(snapshot_root: Path, run_id: str, destination: Path) -> Path:
    """Restore newest valid generation into a new directory; no overwrite."""
    generation = latest_valid_generation(snapshot_root, run_id)
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f"restore destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.parent / f".{destination.name}.restoring_{uuid.uuid4().hex[:8]}"
    staging.mkdir()
    marker = verify_generation(generation, run_id)
    for name, meta in marker["files"].items():
        source = generation / _safe_relative(name) if marker["schema_version"] == 1 else _blob_for(generation, meta)
        target = staging / _safe_relative(name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if _metadata(target) != {"sha256": meta["sha256"], "size": meta["size"]}:
            raise ValueError(f"restore checksum mismatch: {target}")
    if load_manifest(staging)["run_id"] != run_id:
        raise ValueError(f"restored manifest run ID mismatch: {staging}")
    if marker["schema_version"] == 2:
        rebuild_scores_jsonl(staging)
    staging.rename(destination)
    return destination

"""Per-cell immutable attempts and validated progress accounting.

An attempt is accepted only after its result, all declared artifacts and the
last-written commit record agree by checksum.  Interrupted ``.incomplete``
directories remain inspectable but never count as work completed.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from .identity import expected_cell_keys, load_manifest, sha256_file


CellKey = tuple[int, int, str, bool, str]


def _safe_component(value: object) -> str:
    raw = str(value)
    if not raw or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in raw):
        raise ValueError(f"unsafe cell key component: {raw!r}")
    return raw


def cell_key_from_result(result: object) -> CellKey:
    if is_dataclass(result):
        row = asdict(result)
    elif isinstance(result, Mapping):
        row = dict(result)
    else:
        raise TypeError("result must be dataclass or mapping")
    return int(row["repeat"]), int(row["outer_fold"]), str(row["tau"]), bool(row["smote"]), str(row["model"])


def cell_directory(run_dir: Path, key: CellKey) -> Path:
    repeat, fold, tau, smote, model = key
    if repeat < 0 or fold < 0:
        raise ValueError("repeat and fold must be nonnegative")
    return Path(run_dir) / "cells" / f"r{repeat:03d}" / f"f{fold:03d}" / _safe_component(tau) / ("S1" if smote else "S0") / _safe_component(model)


def _json_bytes(value: Any) -> bytes:
    def clean(item: Any) -> Any:
        if isinstance(item, float) and not math.isfinite(item):
            return None
        if isinstance(item, Mapping):
            return {str(key): clean(child) for key, child in item.items()}
        if isinstance(item, (list, tuple)):
            return [clean(child) for child in item]
        return item
    return json.dumps(
        clean(value), ensure_ascii=False, sort_keys=True, indent=2,
        allow_nan=False, default=str,
    ).encode("utf-8")


def _write_durable(path: Path, payload: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def _artifact_bytes(value: Any) -> bytes:
    if isinstance(value, bytes):
        return value
    if isinstance(value, Path):
        return value.read_bytes()
    return _json_bytes(value)


def _file_metadata(path: Path) -> dict[str, object]:
    return {"sha256": sha256_file(path), "size": path.stat().st_size}


def commit_cell(run_dir: Path, result: object, artifacts: Mapping[str, Any]) -> Path:
    """Publish one immutable attempt. A failed attempt remains retryable.

    Artifact names are plain filenames such as ``predictions.json``; no path
    traversal or in-place update is accepted.  Successful cells require both
    prediction and confusion artifacts so their metrics can be audited.
    """
    manifest = load_manifest(run_dir)
    key = cell_key_from_result(result)
    if key not in set(expected_cell_keys(manifest)):
        raise ValueError(f"cell key outside run contract: {key}")
    row = asdict(result) if is_dataclass(result) else dict(result)
    if row.get("status") not in ("selesai", "gagal"):
        raise ValueError("cell status must be selesai or gagal")
    if row["status"] == "selesai" and not {"predictions.json", "confusion.json"}.issubset(artifacts):
        raise ValueError("successful cell requires predictions.json and confusion.json")
    for name in artifacts:
        if name in ("result.json", "commit.json") or Path(name).name != name or not name.endswith(".json"):
            raise ValueError(f"invalid artifact filename: {name!r}")
    parent = cell_directory(run_dir, key)
    parent.mkdir(parents=True, exist_ok=True)
    number = 1
    while True:
        target = parent / f"attempt_{number:04d}"
        staging = parent / f"attempt_{number:04d}.incomplete"
        if target.exists() or staging.exists():
            number += 1
            continue
        try:
            staging.mkdir()
            break
        except FileExistsError:
            number += 1
    if row["status"] == "selesai":
        row["confusion_matrix_path"] = (target / "confusion.json").relative_to(run_dir).as_posix()
    row["artifact_paths"] = {
        name: (target / name).relative_to(run_dir).as_posix() for name in artifacts
    }
    row["run_id"] = manifest["run_id"]
    row["attempt"] = number
    for name, value in artifacts.items():
        _write_durable(staging / name, _artifact_bytes(value))
    _write_durable(staging / "result.json", _json_bytes(row))
    files = {path.name: _file_metadata(path) for path in sorted(staging.iterdir()) if path.is_file()}
    commit = {"schema_version": 1, "run_id": manifest["run_id"], "key": list(key), "attempt": number, "files": files}
    _write_durable(staging / "commit.json", _json_bytes(commit))
    staging.rename(target)
    return target


def verify_attempt(attempt_dir: Path, run_id: str | None = None) -> dict[str, Any]:
    """Return result only if a complete attempt's every byte is intact."""
    attempt_dir = Path(attempt_dir)
    if attempt_dir.name.endswith(".incomplete"):
        raise ValueError(f"incomplete attempt: {attempt_dir}")
    with (attempt_dir / "commit.json").open("r", encoding="utf-8") as stream:
        commit = json.load(stream)
    if commit.get("schema_version") != 1 or not isinstance(commit.get("files"), dict):
        raise ValueError(f"invalid commit: {attempt_dir}")
    if run_id is not None and commit.get("run_id") != run_id:
        raise ValueError(f"wrong run ID: {attempt_dir}")
    declared = set(commit["files"])
    actual = {p.name for p in attempt_dir.iterdir() if p.is_file()} - {"commit.json"}
    if declared != actual:
        raise ValueError(f"attempt artifact set mismatch: {attempt_dir}")
    for name, meta in commit["files"].items():
        if Path(name).name != name:
            raise ValueError(f"unsafe declared artifact: {name!r}")
        path = attempt_dir / name
        if _file_metadata(path) != meta:
            raise ValueError(f"attempt checksum mismatch: {path}")
    with (attempt_dir / "result.json").open("r", encoding="utf-8") as stream:
        row = json.load(stream)
    if row.get("run_id") != commit.get("run_id") or tuple(row.get(k) for k in ("repeat", "outer_fold", "tau", "smote", "model")) != tuple(commit["key"]):
        raise ValueError(f"attempt result identity mismatch: {attempt_dir}")
    if row.get("attempt") != commit.get("attempt") or row.get("status") not in ("selesai", "gagal"):
        raise ValueError(f"attempt result status mismatch: {attempt_dir}")
    if row["status"] == "selesai" and not {"predictions.json", "confusion.json"}.issubset(declared):
        raise ValueError(f"successful attempt missing required artifacts: {attempt_dir}")
    return row


def attempts_for_key(
    run_dir: Path, key: CellKey, run_id: str | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    parent = cell_directory(run_dir, key)
    if not parent.exists():
        return [], []
    if run_id is None:
        run_id = load_manifest(run_dir)["run_id"]
    valid: list[dict[str, Any]] = []
    invalid: list[str] = []
    for path in sorted(parent.glob("attempt_*")):
        if not path.is_dir():
            continue
        # An interrupted staging directory was never committed. Keep it on
        # disk for inspection but do not treat it as a damaged finished cell.
        if path.name.endswith(".incomplete"):
            continue
        try:
            valid.append(verify_attempt(path, run_id))
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            invalid.append(f"{path.relative_to(run_dir).as_posix()}: {type(exc).__name__}: {exc}")
    return valid, invalid


def cell_state(key: CellKey, run_dir: Path, run_id: str | None = None) -> str:
    valid, _invalid = attempts_for_key(run_dir, key, run_id)
    if any(row["status"] == "selesai" for row in valid):
        return "succeeded"
    if any(row["status"] == "gagal" for row in valid):
        return "failed"
    return "pending"


def validate_genes_diagnostics(
    path: Path, expected_partitions: Mapping[str, list[str]], *,
    run_id: str | None = None,
) -> None:
    """Validate a complete fold diagnostic against the frozen split contract."""
    entries = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(entries, list) or len(entries) != len(expected_partitions):
        raise ValueError(f"gene diagnostics partition count mismatch: {path}")
    by_name = {}
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("partisi"), str):
            raise ValueError(f"malformed gene diagnostics entry: {path}")
        if entry["partisi"] in by_name:
            raise ValueError(f"duplicate gene diagnostics partition: {path}")
        by_name[entry["partisi"]] = entry
    if set(by_name) != set(expected_partitions):
        raise ValueError(f"gene diagnostics partition names mismatch: {path}")
    for name, expected_ids in expected_partitions.items():
        entry = by_name[name]
        if entry.get("train_sample_ids") != expected_ids:
            raise ValueError(f"gene diagnostics sample assignment mismatch: {path}, {name}")
        if run_id is not None and entry.get("run_id") != run_id:
            raise ValueError(f"gene diagnostics run ID mismatch: {path}, {name}")
        for label, count_label in (
            ("filtered_genes", "n_gene_filter"),
            ("selected_de_genes", "n_gene_de"),
            ("selected_genes", "n_gene_rfe"),
        ):
            genes = entry.get(label)
            if (not isinstance(genes, list) or not genes or
                any(not isinstance(gene, str) or not gene for gene in genes) or
                len(genes) != len(set(genes)) or entry.get(count_label) != len(genes)):
                raise ValueError(f"gene diagnostics {label} invalid: {path}, {name}")
        if entry.get("n_gene_input", 0) < entry["n_gene_filter"]:
            raise ValueError(f"gene diagnostics input count invalid: {path}, {name}")
        if not set(entry["selected_de_genes"]).issubset(entry["filtered_genes"]):
            raise ValueError(f"DE genes outside filtered genes: {path}, {name}")
        if not set(entry["selected_genes"]).issubset(entry["filtered_genes"]):
            raise ValueError(f"selected genes outside filtered genes: {path}, {name}")
        if run_id is not None:
            diagnostics = entry.get("de_diagnostics")
            if (not isinstance(diagnostics, dict) or
                diagnostics.get("stage2_mode") != "rfe" or
                not set(entry["selected_genes"]).issubset(entry["selected_de_genes"])):
                raise ValueError(f"primary DE/RFE diagnostic mismatch: {path}, {name}")
        digest = hashlib.sha256("\n".join(entry["selected_genes"]).encode("utf-8")).hexdigest()
        if entry.get("selected_genes_sha256") != digest:
            raise ValueError(f"selected gene checksum mismatch: {path}, {name}")


def gene_diagnostics_errors(run_dir: Path, manifest: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    """Return missing/invalid fold diagnostics for runs that require them."""
    if not manifest["contract"]["config"].get("require_genes_diagnostics", False):
        return [], []
    missing: list[str] = []
    invalid: list[str] = []
    for repeat_entry in manifest["splits"]:
        repeat = repeat_entry["repeat"]
        for outer in repeat_entry["outer"]:
            fold = outer["fold"]
            path = Path(run_dir) / "genes" / f"{repeat}_{fold}.json"
            relative = path.relative_to(run_dir).as_posix()
            if not path.is_file():
                missing.append(relative)
                continue
            expected = {"outer_full": outer["train_sample_ids"]}
            expected.update({
                f"inner_{inner['fold']}": inner["train_sample_ids"]
                for inner in outer["inner"]
            })
            try:
                validate_genes_diagnostics(path, expected, run_id=manifest["run_id"])
            except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
                invalid.append(f"{relative}: {type(exc).__name__}: {exc}")
    return missing, invalid


def status_summary(expected_keys: Iterable[CellKey] | None = None, run_dir: Path | None = None) -> dict[str, Any]:
    if run_dir is None:
        raise TypeError("run_dir is required")
    manifest = load_manifest(run_dir)
    keys = list(expected_keys) if expected_keys is not None else expected_cell_keys(manifest)
    if len(keys) != len(set(keys)):
        raise ValueError("expected keys contain duplicates")
    counts = {"succeeded": 0, "failed": 0, "pending": 0}
    invalid: list[str] = []
    interrupted: list[str] = []
    for key in keys:
        valid, bad = attempts_for_key(run_dir, key, manifest["run_id"])
        invalid.extend(bad)
        parent = cell_directory(run_dir, key)
        interrupted.extend(
            path.relative_to(run_dir).as_posix()
            for path in sorted(parent.glob("attempt_*.incomplete")) if path.is_dir()
        )
        counts["succeeded" if any(r["status"] == "selesai" for r in valid) else "failed" if valid else "pending"] += 1
    missing_genes, invalid_genes = gene_diagnostics_errors(run_dir, manifest)
    return {
        "run_id": manifest["run_id"], "run_dir": str(Path(run_dir).resolve()),
        "expected": len(keys), **counts,
        "local_complete": counts["succeeded"] == len(keys) and not invalid and
                          not missing_genes and not invalid_genes,
        "invalid_attempts": invalid,
        "interrupted_attempts": interrupted,
        "missing_gene_diagnostics": missing_genes,
        "invalid_gene_diagnostics": invalid_genes,
    }


def accepted_results(run_dir: Path) -> list[dict[str, Any]]:
    """One result per expected key; first valid success wins, else latest failure."""
    rows: list[dict[str, Any]] = []
    manifest = load_manifest(run_dir)
    for key in expected_cell_keys(manifest):
        valid, _invalid = attempts_for_key(run_dir, key, manifest["run_id"])
        successes = [r for r in valid if r["status"] == "selesai"]
        if successes:
            rows.append(min(successes, key=lambda r: r["attempt"]))
        elif valid:
            rows.append(max(valid, key=lambda r: r["attempt"]))
    return rows


def rebuild_scores_jsonl(run_dir: Path) -> Path:
    """Regenerate a legacy-compatible summary; never use it as resume state."""
    path = Path(run_dir) / "scores.jsonl"
    temporary = path.with_suffix(".jsonl.incomplete")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in accepted_results(run_dir):
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, default=str) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    return path

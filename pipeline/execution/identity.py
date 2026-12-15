"""Immutable experiment identity and per-session provenance.

Only files that can change an experiment enter the run identity.  The machine
and worker count belong to a session, so moving an identical run to Colab does
not silently create a different scientific result.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_SOURCES = (
    "pipeline/cohort.py", "pipeline/config.py", "pipeline/feature_selection.py",
    "pipeline/feature_space.py", "pipeline/filtering.py", "pipeline/gdc.py",
    "pipeline/io_raw.py", "pipeline/models.py", "pipeline/orchestrator.py",
    "pipeline/pam50_genes.py", "pipeline/schema.py", "pipeline/transforms.py",
    "pipeline/validation.py",
)


def _canonical(obj: Any) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False, default=str).encode("utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_record(path: Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    return {"sha256": sha256_file(path), "size": path.stat().st_size}


def default_code_paths(project_root: Path = PROJECT_ROOT) -> list[Path]:
    project_root = Path(project_root)
    paths = [project_root / rel for rel in RUNTIME_SOURCES]
    paths.extend(sorted((project_root / "pipeline" / "execution").glob("*.py")))
    paths.extend(sorted((project_root / "pipeline" / "gates").glob("*.py")))
    paths.extend(sorted((project_root / "pipeline" / "reporting").glob("*.py")))
    for name in ("pyproject.toml", "uv.lock"):
        path = project_root / name
        if path.is_file():
            paths.append(path)
    return paths


@dataclass(frozen=True)
class RunContext:
    run_id: str
    path: Path
    manifest: dict[str, Any]


def initialize_run(
    results_root: Path,
    *,
    n_repeats: int,
    input_paths: Mapping[str, Path],
    split_payload: Any,
    config_payload: Mapping[str, Any],
    code_paths: Sequence[Path] | None = None,
) -> RunContext:
    """Create/reopen exactly one compatible run under ``results_root/runs``.

    ``split_payload`` must contain the actual outer/inner sample assignments,
    rather than just a random seed.  Absolute machine paths are excluded from
    the digest; named input contents and relative source paths are included.
    """
    if n_repeats < 1:
        raise ValueError("n_repeats must be positive")
    if not input_paths:
        raise ValueError("input_paths must identify the source cohort")
    if code_paths is None:
        code_paths = default_code_paths()
    code_records: dict[str, Any] = {}
    for path in code_paths:
        path = Path(path)
        try:
            key = path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
        except ValueError as exc:
            raise ValueError(f"code path outside project: {path}") from exc
        if key in code_records:
            raise ValueError(f"duplicate code path: {key}")
        code_records[key] = _file_record(path)
    input_records = {str(name): _file_record(Path(path)) for name, path in sorted(input_paths.items())}
    contract = {
        "schema_version": 1,
        "n_repeats": int(n_repeats),
        "config": dict(config_payload),
        "inputs": input_records,
        "code": code_records,
        "splits_sha256": hashlib.sha256(_canonical(split_payload)).hexdigest(),
    }
    # Reject NaN/noncanonical parameters before making any directory.
    run_id = hashlib.sha256(_canonical(contract)).hexdigest()[:20]
    manifest = {"run_id": run_id, "contract": contract, "splits": split_payload}
    run_dir = Path(results_root) / "runs" / run_id
    manifest_path = run_dir / "run_manifest.json"
    try:
        run_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        if not manifest_path.is_file():
            raise RuntimeError(f"run directory exists without manifest: {run_dir}")
        existing = load_manifest(run_dir)
        if _canonical(existing) != _canonical(manifest):
            raise RuntimeError(f"run identity collision or modified manifest: {run_dir}")
        return RunContext(run_id, run_dir, existing)
    temporary = run_dir / "run_manifest.json.incomplete"
    with temporary.open("wb") as stream:
        stream.write(_canonical(manifest))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, manifest_path)
    return RunContext(run_id, run_dir, manifest)


def load_manifest(run_dir: Path) -> dict[str, Any]:
    path = Path(run_dir) / "run_manifest.json"
    with path.open("r", encoding="utf-8") as stream:
        manifest = json.load(stream)
    if not isinstance(manifest, dict) or "contract" not in manifest or "run_id" not in manifest:
        raise ValueError(f"invalid run manifest: {path}")
    if hashlib.sha256(_canonical(manifest["contract"])).hexdigest()[:20] != manifest["run_id"]:
        raise ValueError(f"run manifest fingerprint mismatch: {path}")
    if hashlib.sha256(_canonical(manifest.get("splits"))).hexdigest() != manifest["contract"]["splits_sha256"]:
        raise ValueError(f"run manifest split mismatch: {path}")
    return manifest


def expected_cell_keys(manifest: Mapping[str, Any]) -> list[tuple[int, int, str, bool, str]]:
    contract = manifest["contract"]
    method = contract["config"]
    required = ("n_outer_folds", "transform_levels", "smote_levels", "model_levels")
    missing = [name for name in required if name not in method]
    if missing:
        raise ValueError(f"run manifest missing expected-cell config: {missing}")
    return [
        (repeat, fold, str(tau), bool(smote), str(model))
        for repeat in range(int(contract["n_repeats"]))
        for fold in range(int(method["n_outer_folds"]))
        for tau in method["transform_levels"]
        for smote in method["smote_levels"]
        for model in method["model_levels"]
    ]


def record_session(run_dir: Path, metadata: Mapping[str, Any] | None = None) -> Path:
    """Append an immutable session record; environment changes never replace prior records."""
    manifest = load_manifest(run_dir)
    session_dir = Path(run_dir) / "sessions"
    session_dir.mkdir(parents=True, exist_ok=True)
    session_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid.uuid4().hex[:8]
    record = {
        "run_id": manifest["run_id"], "session_id": session_id,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "host": platform.node(), "platform": platform.platform(),
        "python": platform.python_version(), "pid": os.getpid(),
        "metadata": dict(metadata or {}),
    }
    path = session_dir / f"{session_id}.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, ensure_ascii=False, sort_keys=True, indent=2, default=str)
    return path

"""Gate evidence is scoped to one invocation and never clears an experiment cache."""
from __future__ import annotations
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch
import uuid
import joblib
import pandas as pd
from pydeseq2.dds import DeseqDataSet
from pipeline import config
from pipeline import feature_space as fs
from pipeline import orchestrator as orch
from pipeline.filtering import filter_genes_label_free

def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, default=str, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)

def gate_fingerprint(results_dir: Path) -> str:
    """Use the run identity; standalone diagnostics have no approval authority."""
    for filename in ("manifest.json", "run_manifest.json"):
        path = results_dir / filename
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            return str(payload.get("run_id") or payload.get("fingerprint") or
                       hashlib.sha256(path.read_bytes()).hexdigest())
    return os.environ.get("SKRIPSI_RUN_FINGERPRINT", "standalone-unbound")

def gate_session() -> str:
    return os.environ.get("SKRIPSI_GATE_SESSION_ID", "standalone")

def fresh_scratch(name: str, results_dir: Path) -> Path:
    path = results_dir / "gates_scratch" / name / uuid.uuid4().hex
    path.mkdir(parents=True, exist_ok=False)
    return path

@contextmanager
def isolated_gate_cache(results_dir: Path | None = None):
    """Fresh namespace retained for evidence; never delete the experiment cache."""
    path = fresh_scratch("cache", results_dir or config.RESULTS_DIR)
    memory = joblib.Memory(str(path / "features"), verbose=0)
    cached = memory.cache(fs._fit_de_and_rfe_cached.func)
    with patch.object(fs, "_memory", memory), \
         patch.object(fs, "_fit_de_and_rfe_cached", cached), \
         patch.object(orch, "_fit_de_and_rfe_cached", cached), \
         patch.object(orch, "_PIPELINE_MEMORY", joblib.Memory(str(path / "pipeline"), verbose=0)):
        yield cached

def measure_partition_and_de_counts(X_train_outer: pd.DataFrame, y_train_outer: pd.Series) -> dict:
    partitions = orch.compute_inner_partitions(X_train_outer, y_train_outer)
    partitions.append(("outer_full", X_train_outer, y_train_outer))
    counter = {"de": 0, "partition": 0}
    original_de = DeseqDataSet.deseq2
    def count_de(self, *args, **kwargs):
        counter["de"] += 1
        return original_de(self, *args, **kwargs)
    with isolated_gate_cache() as cached:
        original_partition = cached.func
        def count_partition(*args, **kwargs):
            counter["partition"] += 1
            return original_partition(*args, **kwargs)
        with patch.object(DeseqDataSet, "deseq2", count_de), patch.object(cached, "func", count_partition):
            for _name, X_part, y_part in partitions:
                filtered = X_part.loc[:, filter_genes_label_free(X_part)]
                for _ in config.TRANSFORM_LEVELS:
                    cached(filtered, y_part, orch.CODE_VERSION)
    return {
        "n_deseq2_calls": counter["de"], "n_partition_func_calls": counter["partition"],
        "n_partitions": len(partitions), "gate_session_id": gate_session(),
        "run_fingerprint": gate_fingerprint(config.RESULTS_DIR),
        "input_hash": joblib.hash((X_train_outer, y_train_outer)),
    }

def record_gate_result(name: str, passed: bool, sifat: str, details: dict, results_dir: Path) -> Path:
    report_path = results_dir / "gate_report.json"
    fingerprint, session = gate_fingerprint(results_dir), gate_session()
    report = {"gates": {}, "run_fingerprint": fingerprint, "gate_session_id": session}
    if report_path.exists():
        previous = json.loads(report_path.read_text(encoding="utf-8"))
        if previous.get("run_fingerprint") == fingerprint and previous.get("gate_session_id") == session:
            report = previous
    report.setdefault("gates", {})[name] = {
        "lulus": bool(passed), "sifat": sifat, "details": details,
        "run_fingerprint": fingerprint, "gate_session_id": session,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    report.pop("ringkasan", None)
    atomic_json(report_path, report)
    return report_path

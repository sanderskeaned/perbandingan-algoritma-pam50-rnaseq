"""Run gates fail-closed: approval uses only evidence from this invocation."""
from __future__ import annotations
import json
import logging
import os
import time
import uuid
from pipeline.config import RESULTS_DIR
from pipeline.gates import (
    g_benchmark, g_cache_de_count, g_cache_partition_count, g_cache_version,
    g_random_label, g_rf_equivalence, g_smoke_pydeseq2, g_transform_contract,
)
from pipeline.gates._common import atomic_json, gate_fingerprint, record_gate_result
logger = logging.getLogger(__name__)
GATE_SEQUENCE = [
    ("G-smoke", g_smoke_pydeseq2.main),
    ("G-transform", g_transform_contract.main),
    ("G-label-acak", g_random_label.main),
    ("G-cache-versi", g_cache_version.main),
    ("G-cache-jumlah-DE", g_cache_de_count.main),
    ("G-cache-jumlah-partisi", g_cache_partition_count.main),
    ("G-RF", g_rf_equivalence.main),
    ("G-benchmark", g_benchmark.main),
]

def main() -> int:
    logging.basicConfig(level=logging.INFO)
    session = uuid.uuid4().hex
    previous_session = os.environ.get("SKRIPSI_GATE_SESSION_ID")
    os.environ["SKRIPSI_GATE_SESSION_ID"] = session
    path = RESULTS_DIR / "gate_report.json"
    fingerprint = gate_fingerprint(RESULTS_DIR)
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        atomic_json(RESULTS_DIR / "gate_reports" / f"previous-{session}.json", previous)
    atomic_json(path, {"gates": {}, "gate_session_id": session, "run_fingerprint": fingerprint})
    started = time.perf_counter()
    codes = {}
    try:
        for name, fn in GATE_SEQUENCE:
            gate_started = time.perf_counter()
            try:
                code = fn()
            except Exception as exc:
                logger.exception("%s failed", name)
                code = 1
                record_gate_result(name, False, "lunak" if name == "G-RF" else "Keras",
                                   {"error": f"{type(exc).__name__}: {exc}"}, RESULTS_DIR)
            codes[name] = code
            report = json.loads(path.read_text(encoding="utf-8"))
            entry = report.get("gates", {}).get(name, {})
            current = (entry.get("gate_session_id") == session and
                       entry.get("run_fingerprint") == fingerprint)
            if code != 0 or not current:
                record_gate_result(name, False, "lunak" if name == "G-RF" else "Keras",
                                   {"exit_code": code, "missing_current_evidence": not current,
                                    "elapsed_seconds": time.perf_counter() - gate_started,
                                    "previous_details": entry.get("details")}, RESULTS_DIR)
            if name != "G-RF" and (code != 0 or not current or not entry.get("lulus", False)):
                break
        report = json.loads(path.read_text(encoding="utf-8"))
        hard = [name for name, _ in GATE_SEQUENCE if name != "G-RF"]
        statuses = {name: bool(codes.get(name) == 0 and
                    report["gates"].get(name, {}).get("lulus") and
                    report["gates"].get(name, {}).get("gate_session_id") == session and
                    report["gates"].get(name, {}).get("run_fingerprint") == fingerprint)
                    for name in hard}
        passed = all(statuses.values()) and fingerprint != "standalone-unbound"
        report["ringkasan"] = {
            "semua_gerbang_keras_lulus": passed, "fase_8_diizinkan": passed,
            "per_gerbang_keras": statuses, "exit_codes": codes,
            "run_fingerprint": fingerprint, "gate_session_id": session,
            "elapsed_seconds": time.perf_counter() - started,
            "g_rf_lunak_lulus": report["gates"].get("G-RF", {}).get("lulus"),
        }
        atomic_json(path, report)
        atomic_json(RESULTS_DIR / "gate_reports" / f"{session}.json", report)
        print(json.dumps(report["ringkasan"], indent=2))
        return 0 if passed else 1
    finally:
        if previous_session is None:
            os.environ.pop("SKRIPSI_GATE_SESSION_ID", None)
        else:
            os.environ["SKRIPSI_GATE_SESSION_ID"] = previous_session

if __name__ == "__main__":
    raise SystemExit(main())

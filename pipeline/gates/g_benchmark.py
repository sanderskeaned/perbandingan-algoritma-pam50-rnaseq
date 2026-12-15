"""Measure one complete outer fold; failed cells never count as a cheap benchmark."""
from __future__ import annotations
import logging
import math
import os
import platform
import time
from pipeline import config
from pipeline.gates._common import fresh_scratch, isolated_gate_cache, record_gate_result
from pipeline.orchestrator import ALL_CELLS, build_outer_folds, load_full_cohort, run_cell, write_genes_diagnostics
logger = logging.getLogger(__name__)

def main() -> int:
    logging.basicConfig(level=logging.INFO)
    overall_start = time.perf_counter()
    counts, labels, patients = load_full_cohort()
    train_idx, test_idx = build_outer_folds(counts, labels, patients, seed=config.MASTER_SEED)[0]
    X_train, y_train = counts.loc[train_idx], labels.loc[train_idx]
    X_test, y_test = counts.loc[test_idx], labels.loc[test_idx]
    load_seconds = time.perf_counter() - overall_start
    scratch = fresh_scratch("g_benchmark", config.RESULTS_DIR)
    measurements = []
    failure = None
    preparation_seconds = None
    try:
        with isolated_gate_cache(config.RESULTS_DIR):
            started = time.perf_counter()
            write_genes_diagnostics(0, 0, X_train, y_train, scratch)
            preparation_seconds = time.perf_counter() - started
            for tau, smote, model_name in ALL_CELLS:
                started = time.perf_counter()
                result = run_cell(0, 0, tau, smote, model_name,
                                  X_train, y_train, X_test, y_test, scratch)
                elapsed = time.perf_counter() - started
                status = result.status if result is not None else "not_executed"
                score = (result.metrics or {}).get(config.PRIMARY_METRIC) if result else None
                valid = status == "selesai" and score is not None and math.isfinite(score)
                measurements.append({
                    "tau": tau, "smote": smote, "model": model_name, "status": status,
                    "elapsed_seconds": elapsed, "valid": valid,
                    "error": result.error_message if result else "unexpected skipped cell",
                })
                if not valid:
                    failure = f"Benchmark stopped at failed cell: {tau}/{smote}/{model_name}"
                    break
    except Exception as exc:
        logger.exception("Benchmark preparation/execution failed")
        failure = f"{type(exc).__name__}: {exc}"
    elapsed = time.perf_counter() - overall_start
    complete = (failure is None and len(measurements) == len(ALL_CELLS) and
                all(row["valid"] for row in measurements))
    fold_compute = ((preparation_seconds or 0.0) +
                    sum(row["elapsed_seconds"] for row in measurements))
    details = {
        "scope": "one full outer fold, all transformations/SMOTE/models, isolated cold cache",
        "scratch_dir": str(scratch), "expected_cells": len(ALL_CELLS),
        "measured_cells": len(measurements), "cells": measurements, "failure": failure,
        "load_seconds": load_seconds, "preparation_seconds": preparation_seconds,
        "outer_fold_compute_seconds": fold_compute, "total_elapsed_seconds": elapsed,
        "n_repeats_target": config.N_REPEATS_TARGET,
        "estimated_target_hours": (load_seconds + fold_compute * config.N_OUTER_FOLDS *
                                   config.N_REPEATS_TARGET) / 3600 if complete else None,
        "repeat_policy": "No automatic reduction; protocol remains the configured target.",
        "estimate_limit": "One measured fold; not a guarantee, CU price or confidence bound.",
        "hardware": {"platform": platform.platform(), "logical_cpus": os.cpu_count(),
                     "pydeseq2_workers": config.PYDESEQ2_N_CPUS,
                     "sklearn_workers": config.SKLEARN_N_JOBS},
        "cu_consumption": None,
    }
    record_gate_result("G-benchmark", complete, "Keras", details, config.RESULTS_DIR)
    print(f"[G-benchmark] passed={complete}; cells={len(measurements)}/{len(ALL_CELLS)}; "
          f"measured elapsed={elapsed:.1f}s; target repeats={config.N_REPEATS_TARGET}")
    return 0 if complete else 1

if __name__ == "__main__":
    raise SystemExit(main())

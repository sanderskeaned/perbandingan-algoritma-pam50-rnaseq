"""Fase 8b butir 4: selektor Tahap 2 ALTERNATIF -- statistik Tahap 1
(peringkat padj minimum lintas 4 kontras OvR) menggantikan RFE berbasis RF,
pada SATU sel matriks, dibandingkan terhadap sel PRIMER (RFE) yang sama."""
from __future__ import annotations

import logging

from pipeline.config import MASTER_SEED, RESULTS_DIR
from pipeline.orchestrator import build_outer_folds, load_full_cohort, run_cell
from pipeline.supplementary._common import new_output_dir, partition_record, write_summary

logger = logging.getLogger(__name__)

CELL_TAU = "median_ratio_log2"
CELL_SMOTE = False
CELL_MODEL = "knn"


def main() -> dict:
    logging.basicConfig(level=logging.INFO)
    counts, labels, patient_barcode = load_full_cohort()

    outer_folds = build_outer_folds(counts, labels, patient_barcode, seed=MASTER_SEED)
    train_idx, test_idx = outer_folds[0]
    X_train, y_train = counts.loc[train_idx], labels.loc[train_idx]
    X_test, y_test = counts.loc[test_idx], labels.loc[test_idx]

    out_dir = new_output_dir(RESULTS_DIR, "s4_alternative_selector")
    scratch_dir = out_dir / "cells"

    result_rfe = run_cell(
        0, 0, CELL_TAU, CELL_SMOTE, CELL_MODEL, X_train, y_train, X_test, y_test,
        results_dir=scratch_dir / "rfe", stage2_mode="rfe",
    )
    result_de_stat = run_cell(
        0, 0, CELL_TAU, CELL_SMOTE, CELL_MODEL, X_train, y_train, X_test, y_test,
        results_dir=scratch_dir / "de_stat_rank", stage2_mode="de_stat_rank",
    )

    summary = {
        "analysis": "rf_rfe_vs_de_stat_rank_sensitivity",
        "scope": "one_outer_fold_one_cell; not the complete 32-cell matrix",
        "partition": partition_record(train_idx, test_idx),
        "cell": {"tau": CELL_TAU, "smote": CELL_SMOTE, "model": CELL_MODEL},
        "selector_rfe": {"status": result_rfe.status, "metrics": result_rfe.metrics},
        "selector_de_stat_rank": {"status": result_de_stat.status, "metrics": result_de_stat.metrics},
    }
    if (result_rfe.status == "selesai" and result_de_stat.status == "selesai"
            and result_rfe.metrics and result_de_stat.metrics):
        summary["selisih_f1_macro_rfe_minus_de_stat"] = (
            result_rfe.metrics["f1_macro"] - result_de_stat.metrics["f1_macro"]
        )

    out_path = write_summary(out_dir, summary)
    print(f"[s4] {summary}")
    print(f"[s4] Tersimpan: {out_path}")
    if "selisih_f1_macro_rfe_minus_de_stat" not in summary:
        raise RuntimeError(f"Perbandingan S4 tidak lengkap; detail kegagalan tersimpan di {out_path}")
    return summary


if __name__ == "__main__":
    main()

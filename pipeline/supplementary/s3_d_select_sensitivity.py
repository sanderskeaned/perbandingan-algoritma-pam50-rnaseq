"""Fase 8b butir 3: kepekaan d_select in {50, 200} (config.RFE_SENSITIVITY_D_SELECT)
-- dua jalan RFE pada partisi/sel yang sama, dilaporkan berdampingan."""
from __future__ import annotations

import logging

from pipeline.config import MASTER_SEED, RESULTS_DIR, RFE_SENSITIVITY_D_SELECT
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

    out_dir = new_output_dir(RESULTS_DIR, "s3_d_select_sensitivity")
    scratch_dir = out_dir / "cells"

    per_d_select = {}
    for d_select in RFE_SENSITIVITY_D_SELECT:
        result = run_cell(
            0, 0, CELL_TAU, CELL_SMOTE, CELL_MODEL, X_train, y_train, X_test, y_test,
            results_dir=scratch_dir / f"d{d_select}", d_select=d_select, stage2_mode="rfe",
        )
        per_d_select[d_select] = {"status": result.status, "metrics": result.metrics}

    summary = {
        "analysis": "rfe_feature_count_sensitivity",
        "scope": "one_outer_fold_one_cell; not the complete 32-cell matrix",
        "partition": partition_record(train_idx, test_idx),
        "cell": {"tau": CELL_TAU, "smote": CELL_SMOTE, "model": CELL_MODEL},
        "d_select_candidates": RFE_SENSITIVITY_D_SELECT,
        "per_d_select": per_d_select,
    }

    out_path = write_summary(out_dir, summary)
    print(f"[s3] {summary}")
    print(f"[s3] Tersimpan: {out_path}")
    if any(row["status"] != "selesai" or not row["metrics"] for row in per_d_select.values()):
        raise RuntimeError(f"Perbandingan S3 tidak lengkap; detail kegagalan tersimpan di {out_path}")
    return summary


if __name__ == "__main__":
    main()

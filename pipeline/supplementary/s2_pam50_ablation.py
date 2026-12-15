"""Fase 8b butir 2: baseline PAM50-only pada SATU sel dan satu partisi.

Nama modul dan `stage2_mode="pam50_ablation"` historis tetap tersedia agar
perintah lama bekerja. Eksperimen ini memakai hanya gen PAM50 yang tersedia
setelah filter train-only, bukan menghapus semua gen PAM50. Label rujukan juga
berasal dari panggilan PAM50; ini bukan validasi biologis independen.
"""
from __future__ import annotations

import logging

from pipeline.config import MASTER_SEED, RESULTS_DIR
from pipeline.filtering import filter_genes_label_free
from pipeline.orchestrator import build_outer_folds, load_full_cohort, run_cell
from pipeline.pam50_genes import map_pam50_genes_to_matrix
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

    out_dir = new_output_dir(RESULTS_DIR, "s2_pam50_only_baseline")
    scratch_dir = out_dir / "cells"
    kept_train_genes = filter_genes_label_free(X_train)
    mapped_pam50 = map_pam50_genes_to_matrix(kept_train_genes)

    result_primary = run_cell(
        0, 0, CELL_TAU, CELL_SMOTE, CELL_MODEL, X_train, y_train, X_test, y_test,
        results_dir=scratch_dir / "primer", stage2_mode="rfe",
    )
    result_ablation = run_cell(
        0, 0, CELL_TAU, CELL_SMOTE, CELL_MODEL, X_train, y_train, X_test, y_test,
        results_dir=scratch_dir / "pam50_only", stage2_mode="pam50_ablation",
    )

    summary = {
        "analysis": "rfe_200_vs_pam50_only_baseline",
        "scope": "one_outer_fold_one_cell; not an ablation removing PAM50 genes",
        "interpretation_limit": "PAM50-derived reference labels; not independent biological validation",
        "partition": partition_record(train_idx, test_idx),
        "cell": {"tau": CELL_TAU, "smote": CELL_SMOTE, "model": CELL_MODEL},
        "pam50_only_feature_set": {
            "n_mapped_after_train_filter": len(mapped_pam50),
            "gene_ids": sorted(mapped_pam50.values()),
        },
        "primer_rfe_200": {
            "status": result_primary.status,
            "metrics": result_primary.metrics,
        },
        "pam50_only_baseline": {
            "status": result_ablation.status,
            "metrics": result_ablation.metrics,
        },
    }
    if (result_primary.status == "selesai" and result_ablation.status == "selesai"
            and result_primary.metrics and result_ablation.metrics):
        summary["f1_macro_difference_rfe_minus_pam50_only"] = (
            result_primary.metrics["f1_macro"] - result_ablation.metrics["f1_macro"]
        )

    out_path = write_summary(out_dir, summary)
    print(f"[s2] {summary}")
    print(f"[s2] Tersimpan: {out_path}")
    if "f1_macro_difference_rfe_minus_pam50_only" not in summary:
        raise RuntimeError(f"Perbandingan S2 tidak lengkap; detail kegagalan tersimpan di {out_path}")
    return summary


if __name__ == "__main__":
    main()

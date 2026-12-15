"""Fase 8b butir 1 (PRD §4.2 butir 1): kepekaan filter gen bebas-label vs
sadar-label (lama), pada SATU partisi latih nyata (bukan seluruh kohort --
filter sadar-label memakai label, jadi harus dijalankan di dalam satu
partisi latih untuk konsisten dengan disiplin anti-kebocoran, meski hasil
PRIMER pipeline tidak pernah memakainya)."""
from __future__ import annotations

import logging

from pipeline.config import MASTER_SEED, RESULTS_DIR
from pipeline.filtering import filter_genes_label_aware_legacy, filter_genes_label_free
from pipeline.orchestrator import build_outer_folds, load_full_cohort
from pipeline.pam50_genes import map_pam50_genes_to_matrix
from pipeline.supplementary._common import new_output_dir, partition_record, write_summary

logger = logging.getLogger(__name__)


def main() -> dict:
    logging.basicConfig(level=logging.INFO)
    counts, labels, patient_barcode = load_full_cohort()

    outer_folds = build_outer_folds(counts, labels, patient_barcode, seed=MASTER_SEED)
    train_idx, test_idx = outer_folds[0]
    X_train, y_train = counts.loc[train_idx], labels.loc[train_idx]

    kept_free = set(filter_genes_label_free(X_train, gene_meta=None, restrict_protein_coding=False))
    kept_legacy = set(filter_genes_label_aware_legacy(X_train, y_train))

    pam50_map = map_pam50_genes_to_matrix(X_train.columns)
    pam50_ids = set(pam50_map.values())

    intersection = kept_free & kept_legacy
    union = kept_free | kept_legacy
    result = {
        "analysis": "one_outer_train_label_free_vs_legacy_label_aware_filter",
        "scope": "descriptive_sensitivity_only; not a 32-cell model comparison",
        "partition": partition_record(train_idx, test_idx),
        "n_raw_input_genes": counts.shape[1],
        "n_train_samples": len(train_idx),
        "n_genes_label_free": len(kept_free),
        "n_genes_label_aware_legacy": len(kept_legacy),
        "n_intersection": len(intersection),
        "jaccard": len(intersection) / len(union) if union else float("nan"),
        "n_pam50_retained_label_free": len(pam50_ids & kept_free),
        "n_pam50_retained_label_aware_legacy": len(pam50_ids & kept_legacy),
        "pam50_ensembl_ids_lost_by_legacy_filter": sorted(pam50_ids - kept_legacy),
    }

    out_dir = new_output_dir(RESULTS_DIR, "s1_label_filter_sensitivity")
    out_path = write_summary(out_dir, result)
    print(f"[s1] {result}")
    print(f"[s1] Tersimpan: {out_path}")
    return result


if __name__ == "__main__":
    main()

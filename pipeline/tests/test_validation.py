"""Meaningful rejection cases for cohort and split preflight."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pipeline.validation import validate_cohort, validate_split


CLASSES = ["Luminal A", "Luminal B", "Basal-like", "HER2-enriched"]


def _inputs():
    ids = pd.Index([f"s{i}" for i in range(80)])
    counts = pd.DataFrame(np.ones((80, 3), dtype=int), index=ids, columns=["g1", "g2", "g3"])
    labels = pd.Series([c for c in CLASSES for _ in range(20)], index=ids)
    patients = pd.Series([f"p{i}" for i in range(80)], index=ids)
    gene_meta = pd.DataFrame({"gene_type": ["protein_coding"] * 3}, index=counts.columns)
    return counts, labels, patients, gene_meta


def test_current_shape_contract_and_valid_split():
    counts, labels, patients, gene_meta = _inputs()
    validate_cohort(counts, labels, patients, gene_meta)
    train = counts.index[[i for i in range(80) if i % 5 != 0]]
    test = counts.index[[i for i in range(80) if i % 5 == 0]]
    validate_split(train, test, labels, patients)


def test_gene_metadata_column_layout_matches_cached_cohort():
    counts, labels, patients, gene_meta = _inputs()
    gene_meta = gene_meta.reset_index(names="gene_id")
    validate_cohort(counts, labels, patients, gene_meta)
    gene_meta.loc[0, "gene_id"] = "wrong_gene"
    with pytest.raises(ValueError, match="metadata gen"):
        validate_cohort(counts, labels, patients, gene_meta)


@pytest.mark.parametrize("damage", ["duplicate_gene", "missing_label", "zero_library", "negative_count"])
def test_preflight_rejects_corrupt_input(damage):
    counts, labels, patients, gene_meta = _inputs()
    if damage == "duplicate_gene":
        counts.columns = ["g1", "g1", "g3"]
    elif damage == "missing_label":
        labels.iloc[0] = None
    elif damage == "zero_library":
        counts.iloc[0] = 0
    else:
        counts.iloc[0, 0] = -1
    with pytest.raises(ValueError):
        validate_cohort(counts, labels, patients, gene_meta)


def test_split_rejects_patient_leakage():
    counts, labels, patients, _ = _inputs()
    patients.iloc[1] = patients.iloc[0]
    train = counts.index[[i for i in range(80) if i % 5 != 0]]
    test = counts.index[[i for i in range(80) if i % 5 == 0]]
    with pytest.raises(ValueError, match="Pasien"):
        validate_split(train, test, labels, patients)


def test_split_requires_smote_support_in_each_inner_train():
    counts, labels, patients, _ = _inputs()
    train = counts.index[[i for class_start in range(0, 80, 20)
                          for i in range(class_start, class_start + 8)]]
    test = counts.index.difference(train)
    with pytest.raises(ValueError, match="sedikitnya 9"):
        validate_split(train, test, labels, patients)

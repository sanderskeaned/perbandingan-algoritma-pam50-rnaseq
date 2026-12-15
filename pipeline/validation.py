"""Input and split contracts for the primary, patient-level experiment."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.api.types import is_integer_dtype
from math import ceil

from pipeline import config


def validate_cohort(
    counts: pd.DataFrame,
    labels: pd.Series,
    patient_barcode: pd.Series,
    gene_meta: pd.DataFrame,
) -> None:
    """Reject malformed cached input before fitting, without repairing it silently."""
    if counts.empty:
        raise ValueError("Matriks hitungan kosong")
    if not counts.index.is_unique or counts.index.hasnans:
        raise ValueError("ID sampel tidak unik atau kosong")
    if not counts.columns.is_unique or counts.columns.hasnans:
        raise ValueError("ID gen tidak unik atau kosong")
    if not labels.index.equals(counts.index) or not patient_barcode.index.equals(counts.index):
        raise ValueError("Urutan/ID label dan pasien tidak sama dengan matriks hitungan")
    if labels.isna().any() or set(labels.unique()) != set(config.PAM50_CLASSES):
        raise ValueError("Label harus lengkap dan tepat empat kelas PAM50")
    if patient_barcode.isna().any() or not patient_barcode.is_unique:
        raise ValueError("Setiap baris harus mempunyai satu ID pasien yang unik")
    gene_ids = pd.Index(gene_meta["gene_id"]) if "gene_id" in gene_meta else gene_meta.index
    if not gene_ids.is_unique or gene_ids.hasnans or any(
        not isinstance(gene_id, str) or not gene_id.strip() for gene_id in gene_ids
    ):
        raise ValueError("Metadata gen memiliki ID duplikat/kosong")
    if not gene_ids.equals(counts.columns):
        raise ValueError("Urutan/ID metadata gen tidak sama dengan matriks hitungan")

    # Read column blocks to limit temporary memory with ~60,660 genes.
    row_sums = np.zeros(len(counts), dtype=np.float64)
    for start in range(0, counts.shape[1], 256):
        part = counts.iloc[:, start:start + 256]
        if any(not is_integer_dtype(dtype) for dtype in part.dtypes):
            raise ValueError("Hitungan gen harus bertipe integer")
        values = part.to_numpy(dtype=np.float64, copy=False)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Hitungan gen mengandung nilai tidak finite atau negatif")
        row_sums += values.sum(axis=1)
    if (row_sums <= 0).any():
        raise ValueError("Ukuran pustaka nol pada sedikitnya satu sampel")


def validate_split(
    train_ids: pd.Index,
    test_ids: pd.Index,
    labels: pd.Series,
    patient_barcode: pd.Series,
) -> None:
    """Check patient separation and usable class support for outer/inner CV."""
    if not train_ids.is_unique or not test_ids.is_unique:
        raise ValueError("Pembagian memuat ID sampel duplikat")
    if len(train_ids.intersection(test_ids)):
        raise ValueError("Sampel yang sama muncul di train dan test")
    train_patients = set(patient_barcode.loc[train_ids])
    test_patients = set(patient_barcode.loc[test_ids])
    if train_patients & test_patients:
        raise ValueError("Pasien yang sama muncul di train dan test")
    if set(labels.loc[train_ids]) != set(config.PAM50_CLASSES):
        raise ValueError("Train tidak memiliki seluruh kelas PAM50")
    minimum = config.N_INNER_FOLDS
    while minimum - ceil(minimum / config.N_INNER_FOLDS) < config.SMOTE_K_NEIGHBORS + 1:
        minimum += 1
    if (labels.loc[train_ids].value_counts() < minimum).any():
        raise ValueError(
            f"Kelas train terlalu kecil untuk inner CV/SMOTE; "
            f"perlu sedikitnya {minimum} sampel per kelas sebelum {config.N_INNER_FOLDS}-fold"
        )
    if set(labels.loc[test_ids]) != set(config.PAM50_CLASSES):
        raise ValueError("Test tidak memiliki seluruh kelas PAM50; AUC tidak lengkap")

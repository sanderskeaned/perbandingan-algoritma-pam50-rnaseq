"""Penyaringan gen berekspresi rendah pada partisi latih aktif.

Kriteria primer tidak menggunakan label, tetapi tetap harus dipasang di dalam
setiap partisi latih validasi silang. Daftar gen hasil fit diterapkan apa
adanya pada data validasi/uji; data tersebut tidak menentukan daftar gen.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from pipeline.config import (
    GENE_FILTER_MIN_COUNT,
    GENE_FILTER_MIN_SAMPLE_FRAC,
    GENE_FILTER_RESTRICT_PROTEIN_CODING,
    LEGACY_GENE_FILTER_MIN_CLASS_FRAC,
    LEGACY_GENE_FILTER_MIN_COUNT,
)

logger = logging.getLogger(__name__)


def validate_raw_counts(counts: pd.DataFrame) -> None:
    """Periksa kontrak hitungan mentah sebelum filter/DE/transformasi."""
    if not isinstance(counts, pd.DataFrame) or counts.empty:
        raise ValueError("Hitungan mentah harus DataFrame sampel x gen yang tidak kosong")
    if not counts.index.is_unique or not counts.columns.is_unique:
        raise ValueError("ID sampel dan gen pada hitungan mentah harus unik")
    values = counts.to_numpy(copy=False)
    if not np.issubdtype(values.dtype, np.number) or not np.isfinite(values).all():
        raise ValueError("Hitungan mentah harus numerik dan seluruh nilainya berhingga")
    if (values < 0).any():
        raise ValueError("Hitungan mentah harus bilangan bulat tidak negatif")
    # Parquet proyek menghasilkan int64; jangan alokasikan matriks float64
    # sebesar seluruh kohort hanya untuk membuktikan bilangan bulat.
    if not np.issubdtype(values.dtype, np.integer):
        if not np.equal(values, np.floor(values)).all():
            raise ValueError("Hitungan mentah harus bilangan bulat tidak negatif")


def filter_genes_label_free(
    counts: pd.DataFrame,
    gene_meta: pd.DataFrame | None = None,
    min_count: int = GENE_FILTER_MIN_COUNT,
    min_sample_frac: float = GENE_FILTER_MIN_SAMPLE_FRAC,
    restrict_protein_coding: bool = GENE_FILTER_RESTRICT_PROTEIN_CODING,
) -> pd.Index:
    """Gen yang lolos berdasarkan hanya partisi latih yang diberikan.

    counts: SAMPEL x GEN, hitungan mentah (D14 -- orientasi baru).
    gene_meta: indeks gene_id -> gene_type; wajib bila restrict_protein_coding.

    Nilai bawaan MERUJUK config.py (Sedang-19 audit A) -- jangan menulis
    ulang angka rancangan di titik panggil.
    """
    validate_raw_counts(counts)
    if min_count < 0 or not 0 < min_sample_frac <= 1:
        raise ValueError("min_count harus >= 0 dan min_sample_frac harus dalam (0, 1]")
    if restrict_protein_coding and gene_meta is None:
        raise ValueError(
            "restrict_protein_coding=True menuntut gene_meta (Fase 2 PRD "
            "§3b -- ini jalur MENUNGGU PERSETUJUAN, bukan primer)"
        )

    if restrict_protein_coding and "gene_type" not in gene_meta.columns:
        raise ValueError("gene_meta harus mempunyai kolom gene_type")

    n_samples = counts.shape[0]
    expressed = (counts >= min_count).sum(axis=0)
    frac_expressed = expressed / n_samples
    keep = frac_expressed[frac_expressed >= min_sample_frac].index

    if restrict_protein_coding:
        pc_genes = gene_meta.loc[gene_meta["gene_type"] == "protein_coding"].index
        keep = keep.intersection(pc_genes)

    if keep.empty:
        raise ValueError("Tidak ada gen lolos filter pada partisi latih ini")

    logger.info(
        "Filter bebas label: %d/%d gen lolos (min_count=%d, min_frac=%.2f, "
        "protein_coding=%s)",
        len(keep), counts.shape[1], min_count, min_sample_frac,
        restrict_protein_coding,
    )
    return keep


def filter_genes_label_aware_legacy(
    counts: pd.DataFrame,
    labels: pd.Series,
    min_count: int = LEGACY_GENE_FILTER_MIN_COUNT,
    min_class_frac: float = LEGACY_GENE_FILTER_MIN_CLASS_FRAC,
) -> pd.Index:
    """Aturan LAMA (sadar-label): gen lolos bila >= min_class_frac sampel
    berekspresi >= min_count DI DALAM SEKURANG-KURANGNYA SATU kelas.

    HANYA untuk analisis kepekaan (PRD §4.2 butir 1), dijalankan di DALAM
    satu partisi latih sebagai pembanding. TIDAK PERNAH dipakai membangun
    matriks eksperimen utama -- kriteria ini memakai label, sehingga
    menjalankannya di luar partisi latih adalah kebocoran data.
    """
    validate_raw_counts(counts)
    if not isinstance(labels, pd.Series) or not counts.index.equals(labels.index) or labels.isna().any():
        raise ValueError("Label filter legacy harus lengkap dan sejajar dengan hitungan")
    if min_count < 0 or not 0 < min_class_frac <= 1:
        raise ValueError("Parameter filter legacy tidak valid")

    keep = pd.Index([], dtype=counts.columns.dtype)
    per_class_counts: dict[str, int] = {}
    for cls in sorted(labels.unique()):
        cols = labels[labels == cls].index
        cls_counts = counts.loc[cols]
        frac = (cls_counts >= min_count).sum(axis=0) / len(cols)
        passing = frac[frac >= min_class_frac].index
        per_class_counts[cls] = len(passing)
        keep = keep.union(passing)

    logger.info(
        "Filter lama (sadar-label): %d gen lolos (per kelas: %s)",
        len(keep), per_class_counts,
    )
    return keep

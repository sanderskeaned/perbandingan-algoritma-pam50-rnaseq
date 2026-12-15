"""Pembacaan berkas STAR-Counts GDC mentah.

Pola pembacaan TSV diwarisi dari `_arsip_pra_implementasi_*/build_expression_matrix.py`
(diverifikasi bekerja pada seluruh 1.111 berkas fase riset), tetapi orientasi
keluaran diganti sampel x gen (D14 PRD) dan jalur tidak lagi ditanam mentah.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from pipeline.config import DATA_RAW_DIR

logger = logging.getLogger(__name__)

TCGA_BRCA_DIR = DATA_RAW_DIR / "tcga_brca"


def _tsv_path(file_id: str, file_name: str) -> Path:
    return TCGA_BRCA_DIR / file_id / file_name


def read_one_tsv(file_id: str, file_name: str) -> pd.DataFrame:
    """Baca satu berkas STAR-Counts. Baris ringkasan `N_*` dibuang.

    Mengembalikan DataFrame dengan kolom gene_id, gene_name, gene_type,
    unstranded (hitungan mentah)."""
    fp = _tsv_path(file_id, file_name)
    df = pd.read_csv(fp, sep="\t", skiprows=1, header=0)
    df = df[~df["gene_id"].str.startswith("N_")].reset_index(drop=True)
    return df


def canonical_gene_meta(file_id: str, file_name: str) -> pd.DataFrame:
    """Susunan gen rujukan (dari satu berkas), dipakai memvalidasi berkas lain."""
    df = read_one_tsv(file_id, file_name)
    return df[["gene_id", "gene_name", "gene_type"]].copy()


def library_size(file_id: str, file_name: str) -> int:
    """Total hitungan (ukuran pustaka) satu berkas -- dipakai kurasi kohort
    (D1 PRD, prioritas 'pustaka terbesar') dan audit ambang mutu."""
    df = read_one_tsv(file_id, file_name)
    return int(df["unstranded"].sum())


def load_raw_matrix(
    sample_rows: list[dict],
    gene_reference: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Muat matriks hitungan mentah untuk daftar sampel terkurasi.

    sample_rows: list of dict, tiap dict minimal punya 'file_id', 'file_name',
        'sample_barcode'. Biasanya baris dari sample_meta_final (cohort.py).
    gene_reference: gene_meta rujukan; bila None, diambil dari berkas pertama.

    Mengembalikan (counts_df, gene_meta):
        counts_df: SAMPEL x GEN (D14 PRD -- orientasi baru, bukan gen x sampel
            seperti data/processed lama).
        gene_meta: gene_id, gene_name, gene_type, terurut sama dengan kolom
            counts_df.
    """
    if not sample_rows:
        raise ValueError("sample_rows kosong")

    if gene_reference is None:
        first = sample_rows[0]
        gene_reference = canonical_gene_meta(first["file_id"], first["file_name"])

    gene_ids = gene_reference["gene_id"].values
    rows = {}
    mismatched = []
    for i, r in enumerate(sample_rows):
        df = read_one_tsv(r["file_id"], r["file_name"])
        if len(df) != len(gene_reference) or not (df["gene_id"].values == gene_ids).all():
            mismatched.append(r["file_id"])
            df = df.set_index("gene_id").reindex(gene_ids).reset_index()
        rows[r["sample_barcode"]] = df["unstranded"].values
        if (i + 1) % 100 == 0:
            logger.info("%d/%d berkas dimuat", i + 1, len(sample_rows))

    if mismatched:
        logger.warning(
            "%d berkas memerlukan penyelarasan ulang urutan gen: %s",
            len(mismatched), mismatched[:5],
        )

    counts_df = pd.DataFrame.from_dict(rows, orient="index", columns=gene_ids)
    counts_df.index.name = "sample_barcode"
    gene_reference = gene_reference.set_index("gene_id").loc[gene_ids].reset_index()
    return counts_df, gene_reference

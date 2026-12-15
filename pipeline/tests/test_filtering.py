"""Uji `pipeline/filtering.py` dan `pipeline/pam50_genes.py` (Fase 2).

Dijalankan pada DATA NYATA proyek karena regresi F2 (retensi 50 gen PAM50)
hanya bermakna terhadap matriks TCGA-BRCA sesungguhnya."""
from __future__ import annotations

import pandas as pd
import pytest

from pipeline.cohort import curate_cohort, load_inputs
from pipeline.io_raw import load_raw_matrix
from pipeline.config import DATA_RAW_DIR, DATA_PROCESSED_DIR
from pipeline.filtering import filter_genes_label_free, filter_genes_label_aware_legacy
from pipeline.pam50_genes import map_pam50_genes_to_matrix, PAM50_SYMBOL_TO_ENSEMBL


@pytest.fixture(scope="module")
def real_counts_and_meta():
    """Muat matriks nyata untuk kohort 800 -- di-cache ke parquet karena
    pembacaan 800 TSV memakan ~170 detik."""
    cache_counts = DATA_PROCESSED_DIR / "counts_raw_n800.parquet"
    cache_genes = DATA_PROCESSED_DIR / "gene_meta_n800.parquet"
    cache_labels = DATA_PROCESSED_DIR / "labels_n800.parquet"

    if cache_counts.exists() and cache_genes.exists() and cache_labels.exists():
        counts = pd.read_parquet(cache_counts)
        gene_meta = pd.read_parquet(cache_genes)
        labels = pd.read_parquet(cache_labels)["pam50_4class"]
        return counts, gene_meta, labels

    manifest, labels_df, gdc = load_inputs(DATA_RAW_DIR)
    sample_meta, flow = curate_cohort(manifest, labels_df, gdc)
    rows = sample_meta.to_dict("records")
    if not (DATA_RAW_DIR / "tcga_brca" / rows[0]["file_id"]).is_dir():
        pytest.skip("Data mentah belum diunduh; lihat README.md")
    counts, gene_meta = load_raw_matrix(rows)
    labels = sample_meta.set_index("sample_barcode")["pam50_4class"]

    DATA_PROCESSED_DIR.mkdir(exist_ok=True)
    counts.to_parquet(cache_counts)
    gene_meta.to_parquet(cache_genes)
    labels.rename("pam50_4class").to_frame().to_parquet(cache_labels)
    return counts, gene_meta, labels


def test_pam50_gene_count_is_50():
    assert len(PAM50_SYMBOL_TO_ENSEMBL) == 50
    assert len(set(PAM50_SYMBOL_TO_ENSEMBL.values())) == 50  # tidak ada duplikat Ensembl ID


def test_pam50_maps_to_matrix_via_ensembl(real_counts_and_meta):
    counts, gene_meta, labels = real_counts_and_meta
    mapping = map_pam50_genes_to_matrix(counts.columns)
    assert len(mapping) == 50, (
        f"hanya {len(mapping)}/50 gen PAM50 cocok ke matriks lewat Ensembl ID"
    )


def test_filter_label_free_primary_no_protein_coding_restriction(real_counts_and_meta):
    """D2 (dibatalkan sebagai default): jalur PRIMER TIDAK membatasi
    protein_coding. Jumlah gen DIUKUR di sini, bukan diasumsikan dari
    riset (riset mengukur pada kohort 830, bukan 800)."""
    counts, gene_meta, labels = real_counts_and_meta
    kept = filter_genes_label_free(counts, gene_meta, restrict_protein_coding=False)
    assert len(kept) > 0
    # Dicatat sebagai hasil (DoD Fase 2), bukan diasumsikan sama dengan
    # angka riset 28.442 (itu diukur pada kohort 830, bukan 800).
    print(f"\n[HASIL FASE 2] Filter bebas label (primer, tanpa protein_coding) "
          f"pada kohort n={counts.shape[0]}: {len(kept)} gen lolos.")


def test_filter_free_label_retains_all_50_PAM50(real_counts_and_meta):
    """Regresi F2 (design/riset/F_label_pam50_gdc.md): filter LAMA sadar-label
    membuang gen MIA (hanya 49/50 lolos). Filter BARU bebas label harus
    meloloskan seluruh 50/50."""
    counts, gene_meta, labels = real_counts_and_meta
    mapping = map_pam50_genes_to_matrix(counts.columns)
    assert len(mapping) == 50

    kept = filter_genes_label_free(counts, gene_meta, restrict_protein_coding=False)
    pam50_gene_ids = set(mapping.values())
    n_retained = len(pam50_gene_ids & set(kept))
    assert n_retained == 50, (
        f"hanya {n_retained}/50 gen PAM50 lolos filter bebas label -- "
        f"regresi terhadap temuan F2 (filter lama hanya meloloskan 49, "
        f"kehilangan MIA)"
    )


def test_legacy_filter_may_drop_MIA(real_counts_and_meta):
    """Dokumentasi F2: filter LAMA (sadar-label) diketahui membuang MIA.
    Uji ini TIDAK menuntut MIA hilang (bisa saja lolos pada kohort 800 yang
    berbeda dari 830), tetapi mendokumentasikan bahwa filter lama dapat
    meloloskan LEBIH SEDIKIT gen PAM50 daripada filter bebas label --
    yaitu argumen langsung mengapa filter bebas label dipilih."""
    counts, gene_meta, labels = real_counts_and_meta
    mapping = map_pam50_genes_to_matrix(counts.columns)
    pam50_gene_ids = set(mapping.values())

    kept_free = filter_genes_label_free(counts, gene_meta, restrict_protein_coding=False)
    kept_legacy = filter_genes_label_aware_legacy(counts, labels)

    n_free = len(pam50_gene_ids & set(kept_free))
    n_legacy = len(pam50_gene_ids & set(kept_legacy))
    print(f"\n[KEPEKAAN] Gen PAM50 lolos -- bebas label: {n_free}/50, "
          f"sadar label (lama): {n_legacy}/50")
    assert n_free >= n_legacy, (
        "Filter bebas label seharusnya tidak lebih ketat daripada filter "
        "sadar-label lama untuk retensi gen PAM50"
    )


def test_sensitivity_overlap_reported(real_counts_and_meta):
    """PRD §4.2 butir 1: laporkan irisan himpunan gen antara filter bebas
    label dan filter sadar-label lama, sebagai analisis kepekaan wajib."""
    counts, gene_meta, labels = real_counts_and_meta
    kept_free = set(filter_genes_label_free(counts, gene_meta, restrict_protein_coding=False))
    kept_legacy = set(filter_genes_label_aware_legacy(counts, labels))

    intersection = kept_free & kept_legacy
    jaccard = len(intersection) / len(kept_free | kept_legacy)
    print(f"\n[KEPEKAAN] Bebas label: {len(kept_free)} gen | "
          f"Sadar label (lama): {len(kept_legacy)} gen | "
          f"Irisan: {len(intersection)} | Jaccard: {jaccard:.4f}")
    assert len(intersection) > 0


def test_filter_rejects_empty_result_and_invalid_counts():
    X = pd.DataFrame({"gene": [0, 0]}, index=["a", "b"])
    with pytest.raises(ValueError, match="Tidak ada gen"):
        filter_genes_label_free(X, min_count=10, min_sample_frac=0.5)

    invalid = X.copy()
    invalid.loc["a", "gene"] = -1
    with pytest.raises(ValueError, match="tidak negatif"):
        filter_genes_label_free(invalid)


def test_filter_rejects_invalid_threshold_and_duplicate_ids():
    X = pd.DataFrame({"gene": [20, 20]}, index=["a", "b"])
    with pytest.raises(ValueError, match="min_sample_frac"):
        filter_genes_label_free(X, min_sample_frac=0)
    duplicated = X.copy()
    duplicated.index = ["a", "a"]
    with pytest.raises(ValueError, match="unik"):
        filter_genes_label_free(duplicated)

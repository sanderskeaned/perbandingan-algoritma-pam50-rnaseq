"""Ruang fitur yang dipasang ulang pada tiap partisi latih.

Enam langkah pipeline (didaftarkan `01_temuan_riset_kode.md` §G pembuka):
  1. Filter gen bebas label pada partisi latih yang diterima fit().
  2. Selektor DE (Wald OvR) pada hitungan mentah partisi latih.
  3. Transformasi RUJUKAN (median-of-ratios+log2) pada partisi latih.
  4. RFE berbasis RF pada representasi rujukan, disubset ke G_DE -> G_200.
  5. Transformasi tau (T1-T4) pada partisi latih, disubset ke G_200.
  6. Standardisasi (kecuali RF) + SMOTE opsional + pengklasifikasi -- DI
     LUAR modul ini, disusun oleh orchestrator.py sebagai langkah Pipeline
     terpisah setelah FeatureSpaceBuilder.

Langkah 2-4 TIDAK bergantung pada tau -- di-cache tingkat-1 (joblib.Memory)
dengan KUNCI = konten (X_raw, y, code_version) SESUNGGUHNYA yang diberikan.
Karena joblib.Memory melakukan hash KONTEN (bukan identitas objek maupun
identitas pemanggil), kebenaran kunci partisi-vs-lipatan-luar sepenuhnya
bergantung pada PEMANGGIL selalu memberi X_raw/y milik PARTISI LATIH DALAM
yang benar-benar aktif -- BUKAN sesuatu yang perlu dikelola manual di sini.
"""
from __future__ import annotations

import logging

import joblib
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from pipeline.config import (
    CACHE_DIR, GENE_FILTER_MIN_COUNT, GENE_FILTER_MIN_SAMPLE_FRAC,
    RFE_N_FEATURES_TARGET,
)
from pipeline.feature_selection import DEFeatureSelector, RFEFeatureSelector
from pipeline.filtering import filter_genes_label_free, validate_raw_counts
from pipeline.pam50_genes import map_pam50_genes_to_matrix
from pipeline.transforms import TRANSFORMS, MedianRatioLog2Transform

logger = logging.getLogger(__name__)

_memory = joblib.Memory(location=str(CACHE_DIR), verbose=0)


@_memory.cache
def _fit_de_and_rfe_cached(
    X_raw: pd.DataFrame, y: pd.Series, code_version: str,
    d_select: int = RFE_N_FEATURES_TARGET, stage2_mode: str = "rfe",
) -> tuple[list[str], list[str], dict]:
    """Langkah 2-4 pada X_raw yang SUDAH difilter oleh partisi latih.

    TIDAK bergantung tau. Dipanggil sekali per PARTISI
    LATIH (bukan sekali per lipatan luar) -- inilah yang membuat gerbang
    G-cache-jumlah-partisi bernilai 4 (bukan 1) per lipatan luar: tiga
    partisi latih dalam + satu partisi latih luar penuh, MASING-MASING
    memanggil fungsi ini dengan konten X_raw/y yang BERBEDA, sehingga
    joblib TIDAK menyatukan mereka lewat cache hit yang keliru.

    Urutan WAJIB (D9 PRD, verifikasi urutan): DE (langkah 2) dipanggil
    SEBELUM transformasi rujukan (langkah 3) dipasang -- keduanya memang
    tidak saling bergantung secara data, tetapi urutan pemanggilan ini
    sendiri yang diperiksa uji unit `test_de_called_before_reference_transform`.

    `d_select`/`stage2_mode` (Fase 8b, PRD §4.4 analisis pelengkap):
    - `stage2_mode="rfe"` (PRIMER, rancangan beku): RF-RFE pada representasi
      rujukan, `d_select` gen (butir 3 kepekaan: d_select in {50, 200}).
    - `stage2_mode="pam50_ablation"`: G_200 DIGANTI langsung dengan 50 gen
      kanonik PAM50 (irisan dengan gen tersedia di partisi ini) -- menguji
      seberapa besar seleksi fitur data-driven menambah nilai di atas
      signatur biologis yang sudah mapan (butir 2 Fase 8b). `d_select`
      diabaikan pada mode ini.
    - `stage2_mode="de_stat_rank"`: peringkat G_DE berdasar padj MINIMUM
      lintas 4 kontras OvR (statistik Tahap 1), BUKAN RFE berbasis RF --
      selektor Tahap 2 alternatif (butir 4 Fase 8b)."""
    if stage2_mode not in {"rfe", "pam50_ablation", "de_stat_rank"}:
        raise ValueError(f"stage2_mode tidak dikenal: {stage2_mode!r}")

    # Langkah 2: DE pada hitungan MENTAH.
    de = DEFeatureSelector().fit(X_raw, y)
    g_de = de.selected_genes_
    if not g_de and stage2_mode != "pam50_ablation":
        raise ValueError("Tidak ada gen DE yang lolos pada partisi latih ini")

    # Langkah 3: transformasi RUJUKAN pada SELURUH gen partisi latih
    # (faktor ukuran median-of-ratios butuh seluruh gen, bukan subset G_DE).
    ref_transform = MedianRatioLog2Transform(code_version=code_version).fit(X_raw)
    x_ref = ref_transform.transform(X_raw)

    # Langkah 4: seleksi Tahap 2, bergantung mode.
    if stage2_mode == "rfe":
        rfe = RFEFeatureSelector(n_features_to_select=d_select).fit(x_ref[g_de], y)
        g_200 = rfe.selected_genes_
    elif stage2_mode == "pam50_ablation":
        pam50_map = map_pam50_genes_to_matrix(X_raw.columns)
        g_200 = sorted(pam50_map.values())
    else:  # de_stat_rank
        ranked = de.rank_by_de_statistic(g_de)
        g_200 = ranked[:min(d_select, len(ranked))]

    if not g_200:
        raise ValueError("Tidak ada gen terpilih untuk model pada partisi latih ini")

    diagnostics = {
        "n_de_per_kontras": de.per_class_counts_,
        "padj_notna_count": de.padj_notna_count_,
        "de_dispersion_fit_type": de.dispersion_fit_type_,
        "de_requested_dispersion_fit_type": de.requested_dispersion_fit_type_,
        "filtered_genes_sum": int(ref_transform.filtered_genes_.sum()),
        "n_gene_de": len(g_de),
        "n_gene_rfe": len(g_200),
        "stage2_mode": stage2_mode,
        "d_select": d_select,
    }
    return g_de, g_200, diagnostics


def clear_feature_space_cache() -> None:
    """Dipakai gerbang G-cache-versi untuk memulai dari cache kosong pada
    pengujian terkendali."""
    _memory.clear(warn=False)


class FeatureSpaceBuilder(BaseEstimator, TransformerMixin):
    """Kontrak sklearn: fit(X_raw, y) menerima hitungan MENTAH seluruh gen
    sebelum filter; transform(X_raw) memakai daftar gen fit dan
    mengembalikan representasi tau pada gen terpilih."""

    def __init__(
        self, tau: str, code_version: str = "1.0",
        d_select: int = RFE_N_FEATURES_TARGET, stage2_mode: str = "rfe",
        filter_min_count: int = GENE_FILTER_MIN_COUNT,
        filter_min_sample_frac: float = GENE_FILTER_MIN_SAMPLE_FRAC,
    ):
        self.tau = tau
        self.code_version = code_version
        self.d_select = d_select
        self.stage2_mode = stage2_mode
        self.filter_min_count = filter_min_count
        self.filter_min_sample_frac = filter_min_sample_frac

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "FeatureSpaceBuilder":
        if self.tau not in TRANSFORMS:
            raise ValueError(f"tau tidak dikenal: {self.tau!r}")
        validate_raw_counts(X)
        if not isinstance(y, pd.Series) or not X.index.equals(y.index):
            raise ValueError("Label harus Series dengan urutan indeks sama seperti hitungan")

        # Filter tetap bergantung pada distribusi X meskipun tidak memakai y.
        # Karena itu filter dipasang ulang pada setiap inner/outer train, lalu
        # daftar gen yang sama diterapkan pada validation/test.
        self.filtered_genes_ = filter_genes_label_free(
            X, min_count=self.filter_min_count,
            min_sample_frac=self.filter_min_sample_frac,
            restrict_protein_coding=False,
        ).tolist()
        X_filtered = X.loc[:, self.filtered_genes_]

        # Cache tingkat-1: langkah 2-4, tidak bergantung tau.
        g_de, g_200, diagnostics = _fit_de_and_rfe_cached(
            X_filtered, y, self.code_version, self.d_select, self.stage2_mode,
        )
        self.selected_de_genes_ = g_de
        self.selected_genes_ = g_200
        self.diagnostics_ = {
            **diagnostics,
            "n_gene_input": X.shape[1],
            "n_gene_filter": len(self.filtered_genes_),
            "filter_min_count": self.filter_min_count,
            "filter_min_sample_frac": self.filter_min_sample_frac,
        }

        # Langkah 5: transformasi tau pada SELURUH gen partisi latih
        # (bukan hanya G_200 -- faktor normalisasi transformator seperti
        # VST/median-of-ratios butuh seluruh gen untuk menaksir faktor
        # ukuran/dispersi yang representatif, baru disubset setelahnya).
        self.tau_transform_ = TRANSFORMS[self.tau](
            code_version=self.code_version,
        ).fit(X_filtered)
        self.diagnostics_["tau_requested_fit_type"] = getattr(
            self.tau_transform_, "requested_fit_type_", None,
        )
        self.diagnostics_["tau_effective_fit_type"] = getattr(
            self.tau_transform_, "effective_fit_type_", None,
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        validate_raw_counts(X)
        missing = pd.Index(self.filtered_genes_).difference(X.columns)
        if not missing.empty:
            raise ValueError(f"Data transform kehilangan {len(missing)} gen dari fit")
        x_tau = self.tau_transform_.transform(X.loc[:, self.filtered_genes_])
        return x_tau[self.selected_genes_]

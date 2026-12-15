"""Seleksi fitur dua tahap (PRD §4.4, rencana implementasi Fase 4).

Tahap 1 (DE) dan Tahap 2 (RFE) dipertahankan dari
`_arsip_pra_implementasi_*/feature_selection.py` dengan tiga perbaikan:
  1. `TwoStageFeatureSelector` tanda tangan tiga-argumen (tidak kompatibel
     Pipeline, A1 01_temuan_riset_kode.md) DIHAPUS -- digantikan
     `FeatureSpaceBuilder` di feature_space.py yang menerima hanya
     (X_raw, y) sesuai kontrak sklearn.
  2. Ambang lipat-lebih memakai SARINGAN PASCA-HOC (D4 PRD, dibatalkan
     sebagai uji formal -- naskah literal `02_bab2_landasan_teori.tex`
     §2.5.1: p_adj < 0,05 DAN |log2FC| >= 1,0, dua syarat diperiksa
     terpisah).
  3. Diagnostik wajib ditambahkan: padj_notna_count per kontras (R18) dan
     dispersion_fit_type per kontras DE (kelas risiko sama dengan R15 --
     PyDESeq2 dapat beralih diam-diam dari tren dispersi parametrik ke
     rata-rata, TERBUKTI nyata pada uji Fase 3: peringatan ini muncul pada
     data sintetis kecil).
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats
from pydeseq2.default_inference import DefaultInference
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE

from pipeline.config import (
    DE_ALPHA,
    DE_LFC_THRESHOLD,
    PYDESEQ2_N_CPUS,
    RFE_N_ESTIMATORS,
    RFE_N_FEATURES_TARGET,
    RFE_N_JOBS,
    RFE_RANDOM_STATE,
    RFE_STEP,
)
from pipeline.filtering import validate_raw_counts

logger = logging.getLogger(__name__)


class DEFeatureSelector(BaseEstimator, TransformerMixin):
    """Tahap 1. Beroperasi pada hitungan MENTAH (bukan hasil transformasi
    tau) -- model binomial negatif DESeq2 hanya terdefinisi untuk bilangan
    bulat cacahan. Empat uji Wald one-vs-rest (D5 PRD, empat objek
    DeseqDataSet terpisah), digabung (union), saringan PASCA-HOC (D4)."""

    def __init__(
        self, alpha: float = DE_ALPHA, lfc_threshold: float = DE_LFC_THRESHOLD,
        n_cpus: int = PYDESEQ2_N_CPUS,
    ):
        self.alpha = alpha
        self.lfc_threshold = lfc_threshold
        self.n_cpus = n_cpus

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "DEFeatureSelector":
        validate_raw_counts(X)
        if not isinstance(y, pd.Series) or not X.index.equals(y.index) or y.isna().any():
            raise ValueError("Label DE harus lengkap dan sejajar dengan indeks hitungan")
        class_sizes = y.value_counts()
        if len(class_sizes) < 2 or (class_sizes < 2).any():
            raise ValueError("DE membutuhkan sedikitnya dua kelas dan dua sampel per kelas")
        if not 0 < self.alpha < 1 or self.lfc_threshold < 0 or self.n_cpus < 1:
            raise ValueError("Parameter DE tidak valid")

        selected: set[str] = set()
        self.per_class_counts_: dict[str, int] = {}
        self.padj_notna_count_: dict[str, int] = {}
        self.dispersion_fit_type_: dict[str, str] = {}
        self.requested_dispersion_fit_type_: dict[str, str] = {}
        # min padj lintas EMPAT kontras OvR per gen -- statistik ringkas
        # dipakai selektor Tahap 2 ALTERNATIF (Fase 8b butir 4, PRD §4.4):
        # peringkat berbasis signifikansi gabungan, pengganti RFE berbasis RF.
        min_padj_per_gene = pd.Series(np.inf, index=X.columns)
        inference = DefaultInference(n_cpus=self.n_cpus)

        for cls in sorted(y.unique()):
            binary = y.eq(cls).map({True: "target", False: "other"})
            meta = pd.DataFrame({"condition": binary}, index=X.index)
            dds = DeseqDataSet(
                counts=X.astype(int), metadata=meta, design="~condition",
                inference=inference, quiet=True,
            )
            dds.deseq2()
            stats = DeseqStats(
                dds, contrast=["condition", "target", "other"],
                inference=inference, quiet=True,
            )
            stats.summary()
            res = stats.results_df

            # Saringan PASCA-HOC (D4 PRD): dua syarat diperiksa TERPISAH,
            # bukan uji hipotesis formal tunggal.
            sig = res[(res["padj"] < self.alpha) &
                      (res["log2FoldChange"].abs() >= self.lfc_threshold)]

            self.per_class_counts_[cls] = len(sig)
            self.padj_notna_count_[cls] = int(res["padj"].notna().sum())
            # dds.fit_type adalah permintaan. Saat tren parametrik gagal,
            # PyDESeq2 mencatat pilihan yang benar-benar dipakai di uns.
            self.requested_dispersion_fit_type_[cls] = str(dds.fit_type)
            self.dispersion_fit_type_[cls] = str(
                dds.uns.get("disp_function_type", "unknown")
            )
            selected |= set(sig.index)

            padj_this_contrast = res["padj"].reindex(X.columns)
            min_padj_per_gene = np.minimum(min_padj_per_gene, padj_this_contrast.fillna(np.inf))

        self.selected_genes_ = sorted(selected)
        self.min_padj_per_gene_ = min_padj_per_gene
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.selected_genes_]

    def rank_by_de_statistic(self, genes: list[str]) -> list[str]:
        """Urutkan `genes` (biasanya `selected_genes_`/G_DE) menaik menurut
        padj MINIMUM lintas empat kontras OvR -- gen paling signifikan lebih
        dahulu. Dipakai selektor Tahap 2 alternatif (Fase 8b butir 4)."""
        return self.min_padj_per_gene_.loc[genes].sort_values(kind="stable").index.tolist()


class RFEFeatureSelector(BaseEstimator, TransformerMixin):
    """Tahap 2. Beroperasi pada representasi RUJUKAN (median-of-ratios+log2,
    T3) -- dikunci dan dipakai bersama keempat tau (D dari rancangan beku,
    penguncian himpunan gen §2.5.3 naskah)."""

    def __init__(
        self, n_features_to_select: int = RFE_N_FEATURES_TARGET,
        step: float = RFE_STEP, n_estimators: int = RFE_N_ESTIMATORS,
        random_state: int = RFE_RANDOM_STATE, n_jobs: int = RFE_N_JOBS,
    ):
        self.n_features_to_select = n_features_to_select
        self.step = step
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "RFEFeatureSelector":
        if not isinstance(X, pd.DataFrame) or X.empty or not X.columns.is_unique:
            raise ValueError("RFE membutuhkan kandidat gen yang tidak kosong dan unik")
        if (not isinstance(y, pd.Series) or not X.index.equals(y.index)
                or y.isna().any() or y.nunique() < 2):
            raise ValueError("RFE membutuhkan label sejajar dari sedikitnya dua kelas")
        if self.n_features_to_select < 1:
            raise ValueError("n_features_to_select harus >= 1")
        if not np.isfinite(X.to_numpy(copy=False)).all():
            raise ValueError("RFE membutuhkan nilai fitur berhingga")
        n_target = min(self.n_features_to_select, X.shape[1])
        estimator = RandomForestClassifier(
            n_estimators=self.n_estimators, random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        self.rfe_ = RFE(estimator=estimator, n_features_to_select=n_target, step=self.step)
        self.rfe_.fit(X.values, y.values)
        self.selected_genes_ = X.columns[self.rfe_.support_].tolist()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[self.selected_genes_]

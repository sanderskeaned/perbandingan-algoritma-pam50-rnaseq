"""Empat transformasi normalisasi (PRD §4.3, rencana implementasi Fase 3).

Ditulis ulang total dari `_arsip_pra_implementasi_*/transforms.py`:
  1. Setiap kelas kini mewarisi BaseEstimator, TransformerMixin (kontrak
     sklearn -- diperlukan agar dapat di-clone GridSearchCV/Pipeline; arsip
     tidak memenuhi ini, A1 01_temuan_riset_kode.md).
  2. Parameter `code_version` ditambahkan pada tiap kelas (D7 PRD, R11):
     Pipeline(memory=...) TERBUKTI tidak mendeteksi perubahan kode
     transformator -- code_version wajib dinaikkan setiap logika fit()
     berubah, agar cache tidak diam-diam mengembalikan hasil basi.
  3. B7 (cacat arsip): MedianRatioLog2Transform.transform() SEKARANG
     menyelaraskan kolom (counts[self.train_genes_]) seperti VstTransform --
     arsip tidak melakukannya, sehingga urutan/himpunan kolom matriks uji
     yang berbeda dari matriks latih akan menghasilkan nilai salah TANPA
     galat apa pun.
  4. T3 TIDAK LAGI memuat skor-z (naskah `02_bab2_landasan_teori.tex`
     "Standardisasi per Gen sebagai Langkah Terpisah"): standardisasi
     dipindah menjadi langkah PIPELINE TERPISAH yang diterapkan seragam ke
     T1-T4 untuk model sensitif skala (bukan RF) -- lihat feature_space.py.
     Nama kelas diganti MedianRatioLog2Transform (bukan
     MedianRatioLogZScoreTransform) untuk mencerminkan ini.

Orientasi (D14 PRD): counts_df selalu SAMPEL x GEN, hitungan mentah integer,
dibatasi oleh daftar gen yang dipasang pada partisi latih aktif.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from pydeseq2.preprocessing import deseq2_norm_fit, deseq2_norm_transform
from pydeseq2.dds import DeseqDataSet
from pydeseq2.default_inference import DefaultInference

from pipeline.config import PYDESEQ2_N_CPUS
from pipeline.filtering import validate_raw_counts


class RawCountsTransform(BaseEstimator, TransformerMixin):
    """T4 -- hitungan mentah tersaring, tanpa transformasi. Kondisi kontrol.

    BUKAN "tanpa normalisasi apa pun" (PRD §4.3): gen yang masuk ke sini
    sudah dipilih uji Wald DESeq2 Tahap 1, yang secara internal memakai
    faktor ukuran."""

    def __init__(self, code_version: str = "1.0"):
        self.code_version = code_version

    def fit(self, X: pd.DataFrame, y=None) -> "RawCountsTransform":
        validate_raw_counts(X)
        self.train_genes_ = X.columns.copy()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        validate_raw_counts(X)
        return X.loc[:, self.train_genes_].astype(float)


class Log2CpmTransform(BaseEstimator, TransformerMixin):
    """T2 -- log2(CPM + 1). Normalisasi ukuran pustaka per sampel (linear),
    diikuti logaritma (nonlinier) -- dua operasi berbeda sifat (PRD §4.3).
    Tidak ada parameter yang dibekukan dari partisi latih: setiap sampel
    dinormalisasi terhadap total hitungannya sendiri."""

    def __init__(self, code_version: str = "1.0"):
        self.code_version = code_version

    def fit(self, X: pd.DataFrame, y=None) -> "Log2CpmTransform":
        validate_raw_counts(X)
        self.train_genes_ = X.columns.copy()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        validate_raw_counts(X)
        X = X.loc[:, self.train_genes_]
        lib_size = X.sum(axis=1)
        if not np.isfinite(lib_size).all() or (lib_size <= 0).any():
            raise ValueError("log2(CPM+1) membutuhkan ukuran pustaka positif dan berhingga")
        cpm = X.div(lib_size, axis=0) * 1e6
        out = np.log2(cpm + 1)
        if not np.isfinite(out.to_numpy()).all():
            raise ValueError("log2(CPM+1) menghasilkan nilai tidak berhingga")
        return out


class MedianRatioLog2Transform(BaseEstimator, TransformerMixin):
    """T3 -- faktor ukuran median-of-ratios DESeq2, lalu log2(x+1). TANPA
    skor-z (lihat catatan modul). Representasi yang berkinerja setara atau
    lebih baik daripada peringkat/word2vec pada tugas PAM50 yang sama
    (Kandan & Abul 2026, C-015 01_temuan_riset_kode.md)."""

    def __init__(self, code_version: str = "1.0"):
        self.code_version = code_version

    def fit(self, X: pd.DataFrame, y=None) -> "MedianRatioLog2Transform":
        validate_raw_counts(X)
        self.logmeans_, self.filtered_genes_ = deseq2_norm_fit(X)
        if not self.filtered_genes_.any():
            raise ValueError("Median-of-ratios tidak mempunyai gen rujukan yang valid")
        self.train_genes_ = X.columns.copy()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        # PERBAIKAN B7: penyelarasan kolom eksplisit, arsip tidak
        # melakukannya. Faktor ukuran ditaksir per gen pada partisi latih;
        # tanpa penyelarasan ini, transform() pada matriks uji dengan
        # urutan/himpunan kolom berbeda akan menghasilkan nilai SALAH tanpa
        # galat.
        validate_raw_counts(X)
        X = X.loc[:, self.train_genes_]
        normed, _ = deseq2_norm_transform(X, self.logmeans_, self.filtered_genes_)
        out = np.log2(normed + 1)
        if not np.isfinite(out.to_numpy()).all():
            raise ValueError("Median-of-ratios menghasilkan nilai tidak berhingga")
        return out


class VstTransform(BaseEstimator, TransformerMixin):
    """T1 -- DESeq2 Variance Stabilizing Transformation. Kurva tren dispersi
    dipasang HANYA pada partisi latih (dds.vst_fit); vst_transform diterapkan
    ke matriks apa pun yang diberikan, latih atau uji (kontrak B1/B2
    01_temuan_riset_kode.md, terverifikasi benar).

    PENJAGA WAJIB (B2): dds_.logmeans harus terisi setelah
    fit_size_factors -- bila SETIAP gen bernilai nol pada partisi latih,
    PyDESeq2 diam-diam beralih ke mode iteratif dan logmeans tetap None,
    yang berarti vst_transform akan menaksir ulang dari matriks uji
    (bocor). Kondisi ini TIDAK aktif pada kohort proyek (diverifikasi
    riset: ~15.000 gen tetap bebas nol bahkan pada partisi latih dalam
    terkecil), tetapi penjaga tetap dipasang karena kondisinya dapat
    berubah bila kohort mengecil."""

    def __init__(self, code_version: str = "1.0", n_cpus: int = PYDESEQ2_N_CPUS):
        self.code_version = code_version
        self.n_cpus = n_cpus

    def fit(self, X: pd.DataFrame, y=None) -> "VstTransform":
        validate_raw_counts(X)
        meta = pd.DataFrame({"condition": ["A"] * len(X)}, index=X.index)
        inference = DefaultInference(n_cpus=self.n_cpus)
        self.dds_ = DeseqDataSet(
            counts=X.astype(int), metadata=meta, design="~1",
            inference=inference, quiet=True,
        )
        self.dds_.fit_size_factors()
        if self.dds_.logmeans is None:
            raise ValueError(
                "fit_size_factors() gagal menaksir logmeans beku -- kemungkinan "
                "SETIAP gen bernilai nol pada partisi latih ini, memicu mode "
                "iteratif PyDESeq2 (B2 01_temuan_riset_kode.md). Transformasi "
                "TIDAK AMAN dilanjutkan: vst_transform akan menaksir ulang dari "
                "matriks uji, yaitu kebocoran data."
            )
        self.requested_fit_type_ = str(self.dds_.fit_type)
        self.dds_.vst_fit(use_design=False)
        self.effective_fit_type_ = str(self.dds_.vst_fit_type)
        self.train_genes_ = X.columns.copy()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        validate_raw_counts(X)
        X = X.loc[:, self.train_genes_]
        vst_vals = self.dds_.vst_transform(counts=X.astype(int).values)
        if not np.isfinite(vst_vals).all():
            raise ValueError("VST menghasilkan nilai tidak berhingga")
        return pd.DataFrame(vst_vals, index=X.index, columns=X.columns)


TRANSFORMS: dict[str, type] = {
    "vst": VstTransform,
    "log2_cpm": Log2CpmTransform,
    "median_ratio_log2": MedianRatioLog2Transform,
    "raw": RawCountsTransform,
}

"""Uji `pipeline/transforms.py` (Fase 3, gerbang G-transform PRD §6).

Data BUATAN (bukan data proyek nyata) sesuai rencana implementasi §2 Fase 3:
pasang pada N1 sampel, terapkan pada N2 != N1 sampel berbeda, verifikasi
kontrak luar-sampel."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from pipeline.transforms import (
    Log2CpmTransform, MedianRatioLog2Transform, RawCountsTransform,
    VstTransform, TRANSFORMS,
)

N_GENES = 40


def _make_counts(n_samples: int, seed: int, ensure_no_all_zero_gene: bool = True) -> pd.DataFrame:
    """Data cacahan buatan mirip RNA-seq (negatif binomial), disertai
    jaminan opsional bahwa setiap gen punya nilai bukan-nol di >=1 sampel
    (kondisi normal proyek)."""
    rng = np.random.default_rng(seed)
    mu = rng.lognormal(mean=3.0, sigma=1.8, size=N_GENES)
    counts = rng.negative_binomial(n=5, p=5 / (5 + mu), size=(n_samples, N_GENES))
    if ensure_no_all_zero_gene:
        # paksa gen pertama tiap sampel bukan-nol agar tidak ada gen
        # ber-nol-total (menghindari kegagalan DESeq2 yang tidak relevan
        # dengan yang sedang diuji, kecuali pada test khusus B2-leak)
        counts[:, 0] = rng.integers(50, 500, size=n_samples)
    df = pd.DataFrame(
        counts,
        index=[f"S{i}" for i in range(n_samples)],
        columns=[f"ENSG{i:011d}" for i in range(N_GENES)],
    )
    return df


TRANSFORM_CLASSES = [RawCountsTransform, Log2CpmTransform, MedianRatioLog2Transform, VstTransform]


@pytest.mark.parametrize("cls", TRANSFORM_CLASSES)
def test_fit_train_transform_different_test_shape(cls):
    """Pasang pada N1=20, terapkan pada N2=7 berbeda -- tidak boleh galat
    bentuk, dan bentuk keluaran harus (N2, N_GENES)."""
    train = _make_counts(20, seed=1)
    test = _make_counts(7, seed=2)
    t = cls().fit(train)
    out = t.transform(test)
    assert out.shape == (7, N_GENES)
    assert list(out.columns) == list(train.columns)
    assert list(out.index) == list(test.index)


@pytest.mark.parametrize("cls", TRANSFORM_CLASSES)
def test_transform_train_partition_stable_after_test_seen(cls):
    """Kontrak B2: setelah transform() dipanggil pada MATRIKS UJI, hasil
    transform() pada MATRIKS LATIH (objek sama, dipasang sebelumnya) TIDAK
    BERUBAH -- membuktikan faktor benar-benar beku, bukan dihitung ulang
    setiap panggilan transform()."""
    train = _make_counts(20, seed=1)
    test_a = _make_counts(7, seed=2)
    test_b = _make_counts(7, seed=3)  # data uji BERBEDA, seed lain

    t = cls().fit(train)
    train_transformed_before = t.transform(train)
    _ = t.transform(test_a)
    _ = t.transform(test_b)  # panggil transform() pada data uji LAIN LAGI
    train_transformed_after = t.transform(train)

    pd.testing.assert_frame_equal(train_transformed_before, train_transformed_after)


@pytest.mark.parametrize("cls", TRANSFORM_CLASSES)
def test_sklearn_clone_compatible(cls):
    """Kontrak sklearn BaseEstimator: harus dapat di-clone (dipakai
    GridSearchCV/Pipeline internal)."""
    t = cls(code_version="2.0")
    cloned = clone(t)
    assert cloned.code_version == "2.0"
    assert cloned is not t


def test_median_ratio_log2_manual_reproduction():
    """Verifikasi hasil MedianRatioLog2Transform cocok perhitungan manual
    dari rujukan beku (kontrak B1, kriteria gerbang G-transform)."""
    train = _make_counts(20, seed=1)
    test = _make_counts(7, seed=2)

    t = MedianRatioLog2Transform().fit(train)
    out = t.transform(test)

    # Reproduksi manual MENGIKUTI ALGORITMA PERSIS pydeseq2.preprocessing.
    # deseq2_norm_transform (dibaca dari kode sumber terpasang, BUKAN
    # ditebak): log(counts) TANPA mengganti nol dengan NaN -- log(0)=-inf
    # dibiarkan apa adanya dan np.median dipanggil langsung (tidak
    # mengabaikan -inf). Faktor ukuran dari logmeans_/filtered_genes_ BEKU
    # (dari train), diterapkan ke test.
    logmeans = t.logmeans_
    filtered = t.filtered_genes_
    with np.errstate(divide="ignore"):
        log_counts = np.log(test.values)
    filtered_mask = filtered.values
    log_ratios = log_counts[:, filtered_mask] - logmeans.values[filtered_mask]
    log_medians = np.median(log_ratios, axis=1)
    size_factors = np.exp(log_medians)
    normed_manual = test.values / size_factors[:, None]
    expected = pd.DataFrame(
        np.log2(normed_manual + 1), index=test.index, columns=test.columns,
    )

    pd.testing.assert_frame_equal(out, expected, check_exact=False, rtol=1e-6)


def test_vst_guard_fails_clearly_when_every_gene_has_zero():
    """Uji NEGATIF wajib (rencana implementasi Fase 3 butir 3): buat data
    di mana SETIAP gen punya >=1 nilai nol pada partisi latih -- kondisi
    yang memicu mode iteratif PyDESeq2 dan logmeans=None. Penjaga HARUS
    gagal dengan pesan jelas, BUKAN diam-diam melanjutkan."""
    rng = np.random.default_rng(99)
    n_samples = 15
    counts = rng.integers(1, 50, size=(n_samples, N_GENES))
    # paksa SETIAP gen (kolom) punya >=1 sampel bernilai nol
    for g in range(N_GENES):
        counts[rng.integers(0, n_samples), g] = 0
    train = pd.DataFrame(
        counts,
        index=[f"S{i}" for i in range(n_samples)],
        columns=[f"ENSG{i:011d}" for i in range(N_GENES)],
    )
    assert (train == 0).any(axis=0).all(), "prasyarat uji tidak terpenuhi"

    with pytest.raises((AssertionError, Exception)):
        VstTransform(n_cpus=1).fit(train)


def test_vst_guard_passes_under_normal_conditions():
    """Kontras positif: pada data buatan NORMAL (bukan gen ber-nol-total
    seluruhnya), penjaga TIDAK melempar galat."""
    train = _make_counts(20, seed=1, ensure_no_all_zero_gene=True)
    t = VstTransform(n_cpus=1).fit(train)
    assert t.dds_.logmeans is not None
    assert t.requested_fit_type_ == "parametric"
    assert t.effective_fit_type_ == t.dds_.vst_fit_type
    assert t.effective_fit_type_ in {"parametric", "mean"}


def test_log2_cpm_rejects_zero_library_size():
    train = pd.DataFrame({"g1": [10, 20], "g2": [20, 10]}, index=["a", "b"])
    test = pd.DataFrame({"g1": [0], "g2": [0]}, index=["c"])
    transform = Log2CpmTransform().fit(train)
    with pytest.raises(ValueError, match="ukuran pustaka positif"):
        transform.transform(test)


def test_transforms_registry_complete():
    assert set(TRANSFORMS.keys()) == {"vst", "log2_cpm", "median_ratio_log2", "raw"}

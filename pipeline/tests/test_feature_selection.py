"""Uji `pipeline/feature_selection.py` (Fase 4) -- langsung pada
`DEFeatureSelector`/`RFEFeatureSelector`, terpisah dari
`test_feature_space.py` yang menguji lewat `FeatureSpaceBuilder`."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pipeline.feature_selection import DEFeatureSelector, RFEFeatureSelector

N_GENES = 60
CLASSES = ["Luminal A", "Luminal B", "Basal-like", "HER2-enriched"]


def _make_counts_labels(n_per_class: int, seed: int) -> tuple[pd.DataFrame, pd.Series]:
    """Sinyal diferensial nyata (sama seperti `test_feature_space.py`):
    5 gen per kelas dengan efek 16x, agar DE Tahap 1 benar-benar meloloskan
    gen (data acak murni menghasilkan DE kosong -- ditemukan sebagai bug
    nyata saat menulis uji Fase 4)."""
    rng = np.random.default_rng(seed)
    n_total = n_per_class * len(CLASSES)
    base_mu = rng.lognormal(mean=3.0, sigma=1.0, size=N_GENES)
    idx = [f"S{i}" for i in range(n_total)]
    labels = [c for c in CLASSES for _ in range(n_per_class)]

    counts = np.zeros((n_total, N_GENES), dtype=int)
    for i, label in enumerate(labels):
        cls_idx = CLASSES.index(label)
        mu = base_mu.copy()
        mu[cls_idx * 5: cls_idx * 5 + 5] *= 16.0
        counts[i] = rng.negative_binomial(n=8, p=8 / (8 + mu))
    counts[:, N_GENES - 1] = rng.integers(50, 500, size=n_total)

    X = pd.DataFrame(counts, index=idx, columns=[f"ENSG{i:011d}" for i in range(N_GENES)])
    y = pd.Series(labels, index=idx, name="pam50_4class")
    return X, y


def test_de_selector_finds_injected_signal():
    X, y = _make_counts_labels(8, seed=1)
    de = DEFeatureSelector().fit(X, y)
    # 20 gen ber-sinyal (5 per kelas x 4 kelas) ditanam -- selektor DE
    # harus menemukan SEBAGIAN BESARNYA (bukan seluruhnya wajib, noise
    # binomial-negatif dapat membuat sebagian tidak lolos ambang).
    injected = set(X.columns[:20])
    found = set(de.selected_genes_)
    assert len(found & injected) >= 10


def test_de_selector_diagnostics_complete():
    X, y = _make_counts_labels(8, seed=2)
    de = DEFeatureSelector().fit(X, y)
    assert set(de.per_class_counts_.keys()) == set(CLASSES)
    assert set(de.padj_notna_count_.keys()) == set(CLASSES)
    assert set(de.dispersion_fit_type_.keys()) == set(CLASSES)
    assert set(de.requested_dispersion_fit_type_.keys()) == set(CLASSES)
    for cls in CLASSES:
        assert de.dispersion_fit_type_[cls] in {"parametric", "mean"}
        assert de.requested_dispersion_fit_type_[cls] == "parametric"


def test_de_selector_transform_subsets_columns():
    X, y = _make_counts_labels(8, seed=3)
    de = DEFeatureSelector().fit(X, y)
    out = de.transform(X)
    assert list(out.columns) == de.selected_genes_


def test_de_selector_rank_by_de_statistic_orders_by_significance():
    X, y = _make_counts_labels(10, seed=4)
    de = DEFeatureSelector().fit(X, y)
    ranked = de.rank_by_de_statistic(de.selected_genes_)

    assert set(ranked) == set(de.selected_genes_)
    padj_values = de.min_padj_per_gene_.loc[ranked].values
    assert list(padj_values) == sorted(padj_values)  # menaik (paling signifikan dulu)


def test_de_selector_min_padj_per_gene_covers_all_genes():
    X, y = _make_counts_labels(8, seed=5)
    de = DEFeatureSelector().fit(X, y)
    assert set(de.min_padj_per_gene_.index) == set(X.columns)
    assert (de.min_padj_per_gene_ >= 0).all()


def test_rfe_selector_respects_n_features_to_select():
    X, y = _make_counts_labels(10, seed=6)
    de = DEFeatureSelector().fit(X, y)
    x_de = de.transform(X)
    rfe = RFEFeatureSelector(n_features_to_select=5).fit(x_de, y)
    assert len(rfe.selected_genes_) == min(5, x_de.shape[1])


def test_rfe_selector_clips_to_available_genes_when_target_too_large():
    X, y = _make_counts_labels(8, seed=7)
    de = DEFeatureSelector().fit(X, y)
    x_de = de.transform(X)
    rfe = RFEFeatureSelector(n_features_to_select=10_000).fit(x_de, y)
    assert len(rfe.selected_genes_) == x_de.shape[1]


def test_rfe_selector_transform_subsets_columns():
    X, y = _make_counts_labels(8, seed=8)
    de = DEFeatureSelector().fit(X, y)
    x_de = de.transform(X)
    rfe = RFEFeatureSelector(n_features_to_select=5).fit(x_de, y)
    out = rfe.transform(x_de)
    assert list(out.columns) == rfe.selected_genes_


def test_rfe_selector_uses_configured_n_jobs():
    """Regresi: `n_jobs` sebelumnya ditanam literal (1) alih-alih memakai
    `config.RFE_N_JOBS` -- verifikasi parameter benar-benar dapat diatur
    dan tersimpan (kontrak sklearn get_params)."""
    rfe = RFEFeatureSelector(n_jobs=2)
    assert rfe.get_params()["n_jobs"] == 2


def test_de_and_rfe_fail_clearly_on_degenerate_partitions():
    X = pd.DataFrame({"gene": [10, 11, 12]}, index=["a", "b", "c"])
    y = pd.Series(["A", "A", "B"], index=X.index)
    with pytest.raises(ValueError, match="dua sampel per kelas"):
        DEFeatureSelector().fit(X, y)
    with pytest.raises(ValueError, match="tidak kosong"):
        RFEFeatureSelector().fit(X.iloc[:, :0], y)

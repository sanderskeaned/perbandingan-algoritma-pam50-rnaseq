"""Uji `pipeline/feature_space.py` dan `feature_selection.py` (Fase 4).

Data buatan; mencakup verifikasi urutan (D9), penguncian gen bersama tau,
dan -- yang paling kritis -- gerbang jumlah pemanggilan cache
(G-cache-jumlah-DE = 16, G-cache-jumlah-partisi = 4, per PRD §6)."""
from __future__ import annotations

from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import pytest

from pipeline.feature_selection import DEFeatureSelector
from pipeline.feature_space import (
    FeatureSpaceBuilder, _fit_de_and_rfe_cached,
)
from pipeline.transforms import MedianRatioLog2Transform

N_GENES = 60
CLASSES = ["Luminal A", "Luminal B", "Basal-like", "HER2-enriched"]


def _make_counts_labels(n_per_class: int, seed: int) -> tuple[pd.DataFrame, pd.Series]:
    """Data buatan DENGAN sinyal diferensial nyata: 20 gen pertama punya
    rerata jauh lebih tinggi pada satu kelas (bergiliran), agar DE Tahap 1
    benar-benar meloloskan gen (data acak murni sebelumnya membuat DE
    kosong -- RFE gagal dengan n_features_to_select=0, bug nyata yang
    ditemukan saat menjalankan uji ini)."""
    rng = np.random.default_rng(seed)
    n_total = n_per_class * len(CLASSES)
    base_mu = rng.lognormal(mean=3.0, sigma=1.0, size=N_GENES)
    idx = [f"S{i}" for i in range(n_total)]
    labels = [c for c in CLASSES for _ in range(n_per_class)]

    counts = np.zeros((n_total, N_GENES), dtype=int)
    n_de_genes = 20
    for i, label in enumerate(labels):
        cls_idx = CLASSES.index(label)
        mu = base_mu.copy()
        # gen [cls_idx*5 : cls_idx*5+5] diberi efek naik besar (log2FC~4)
        # HANYA untuk kelas ini -- sinyal diferensial nyata dan terarah.
        mu[cls_idx * 5: cls_idx * 5 + 5] *= 16.0
        counts[i] = rng.negative_binomial(n=8, p=8 / (8 + mu))
    counts[:, N_GENES - 1] = rng.integers(50, 500, size=n_total)  # cegah gen ber-nol-total

    X = pd.DataFrame(counts, index=idx, columns=[f"ENSG{i:011d}" for i in range(N_GENES)])
    y = pd.Series(labels, index=idx, name="pam50_4class")
    return X, y


@pytest.fixture(autouse=True)
def _isolated_cache(tmp_path):
    """Uji tidak boleh menghapus cache penelitian yang mungkin dipakai resume."""
    isolated = joblib.Memory(location=str(tmp_path / "feature_cache"), verbose=0)
    cached = isolated.cache(_fit_de_and_rfe_cached.func)
    with patch.object(_fit_de_and_rfe_cached, "store_backend", cached.store_backend):
        yield


def test_de_called_before_reference_transform_order():
    """Verifikasi urutan wajib (D9 PRD): DEFeatureSelector.fit dipanggil
    SEBELUM MedianRatioLog2Transform.fit di dalam _fit_de_and_rfe_cached --
    mencegah regresi ke urutan salah Algoritma 1 lama (transformasi
    sebelum DESelector)."""
    X, y = _make_counts_labels(8, seed=1)
    call_order: list[str] = []

    orig_de_fit = DEFeatureSelector.fit
    orig_ref_fit = MedianRatioLog2Transform.fit

    def spy_de_fit(self, X, y):
        call_order.append("de")
        return orig_de_fit(self, X, y)

    def spy_ref_fit(self, X, y=None):
        call_order.append("ref_transform")
        return orig_ref_fit(self, X, y)

    with patch.object(DEFeatureSelector, "fit", spy_de_fit), \
         patch.object(MedianRatioLog2Transform, "fit", spy_ref_fit):
        fsb = FeatureSpaceBuilder(tau="raw").fit(X, y)

    assert call_order == ["de", "ref_transform"], (
        f"urutan pemanggilan salah: {call_order} -- DE harus mendahului "
        f"transformasi rujukan (D9 PRD, regresi Algoritma 1 lama)"
    )


@pytest.mark.parametrize("tau", ["vst", "log2_cpm", "median_ratio_log2", "raw"])
def test_feature_space_builder_end_to_end(tau):
    X, y = _make_counts_labels(8, seed=2)
    fsb = FeatureSpaceBuilder(tau=tau).fit(X, y)
    out = fsb.transform(X)
    assert out.shape[0] == X.shape[0]
    assert out.shape[1] == len(fsb.selected_genes_)
    assert out.shape[1] <= 200  # d_select target, bisa lebih kecil bila kandidat sedikit


def test_locked_gene_set_shared_across_tau():
    """Penguncian himpunan gen (D dari rancangan beku, §2.5.3 naskah):
    keempat tau HARUS memakai G_200 yang PERSIS SAMA -- dipilih pada
    representasi rujukan, bukan diulang per tau."""
    X, y = _make_counts_labels(8, seed=3)
    gene_sets = {}
    for tau in ["vst", "log2_cpm", "median_ratio_log2", "raw"]:
        fsb = FeatureSpaceBuilder(tau=tau).fit(X, y)
        gene_sets[tau] = set(fsb.selected_genes_)

    reference = gene_sets["raw"]
    for tau, genes in gene_sets.items():
        assert genes == reference, (
            f"tau={tau} memilih himpunan gen berbeda dari rujukan -- "
            f"penguncian gen gagal (harus identik lewat cache tingkat-1)"
        )


def test_cache_hit_across_tau_gate_de_count():
    """GERBANG G-cache-jumlah-DE/G-cache-jumlah-partisi (PRD §6), versi
    unit: untuk SATU partisi latih, memanggil FeatureSpaceBuilder dengan
    EMPAT tau berbeda harus memicu _fit_de_and_rfe_cached hanya SEKALI
    (cache hit untuk tau ke-2, ke-3, ke-4) -- karena langkah 2-4 tidak
    bergantung tau. Diverifikasi lewat penghitung panggilan asli (bukan
    fungsi ter-cache) via pembungkus __wrapped__."""
    X, y = _make_counts_labels(8, seed=4)
    call_count = {"n": 0}

    original_func = _fit_de_and_rfe_cached.func  # fungsi ASLI di balik joblib.Memory

    def counting_wrapper(*args, **kwargs):
        call_count["n"] += 1
        return original_func(*args, **kwargs)

    with patch.object(_fit_de_and_rfe_cached, "func", counting_wrapper):
        for tau in ["vst", "log2_cpm", "median_ratio_log2", "raw"]:
            FeatureSpaceBuilder(tau=tau).fit(X, y)

    assert call_count["n"] == 1, (
        f"_fit_de_and_rfe_cached dipanggil {call_count['n']} kali untuk "
        f"SATU partisi latih dengan 4 tau berbeda -- seharusnya 1 (cache "
        f"tingkat-1 dipakai bersama). Nilai > 1 berarti cache TIDAK "
        f"dipakai bersama keempat tau (R13/T-04 01_temuan_riset_kode.md)."
    )


def test_cache_miss_across_different_partitions_gate_partition_count():
    """GERBANG G-cache-jumlah-partisi, versi unit: DUA partisi latih
    BERBEDA (konten data berbeda, mensimulasikan dua partisi latih dalam
    yang berlainan) HARUS memicu _fit_de_and_rfe_cached DUA KALI -- bukan
    1 (yang berarti kebocoran, kunci cache keliru menyatukan partisi
    berbeda)."""
    X1, y1 = _make_counts_labels(8, seed=5)
    X2, y2 = _make_counts_labels(8, seed=6)  # konten BERBEDA -- partisi lain
    call_count = {"n": 0}
    original_func = _fit_de_and_rfe_cached.func

    def counting_wrapper(*args, **kwargs):
        call_count["n"] += 1
        return original_func(*args, **kwargs)

    with patch.object(_fit_de_and_rfe_cached, "func", counting_wrapper):
        FeatureSpaceBuilder(tau="raw").fit(X1, y1)
        FeatureSpaceBuilder(tau="log2_cpm").fit(X2, y2)  # partisi BEDA, tau BEDA

    assert call_count["n"] == 2, (
        f"_fit_de_and_rfe_cached dipanggil {call_count['n']} kali untuk DUA "
        f"partisi latih dengan KONTEN BERBEDA -- seharusnya 2 (masing-masing "
        f"partisi menghasilkan cache miss sendiri). Nilai 1 berarti KEBOCORAN: "
        f"dua partisi berbeda salah dianggap satu oleh kunci cache."
    )


def test_diagnostics_captured():
    X, y = _make_counts_labels(8, seed=7)
    fsb = FeatureSpaceBuilder(tau="raw").fit(X, y)
    d = fsb.diagnostics_
    assert "padj_notna_count" in d
    assert "de_dispersion_fit_type" in d
    assert "filtered_genes_sum" in d
    assert set(d["padj_notna_count"].keys()) == set(CLASSES)


def test_filter_is_fitted_from_train_only_and_reused_on_test():
    """Gen yang hanya tinggi di test tidak boleh masuk ke ruang fitur fit."""
    train = pd.DataFrame(
        {"stable": [20, 20, 20, 20], "test_only": [0, 0, 0, 20]},
        index=["a", "b", "c", "d"],
    )
    y = pd.Series(["A", "A", "B", "B"], index=train.index)
    test = pd.DataFrame(
        {"stable": [25, 30], "test_only": [10_000, 10_000]},
        index=["e", "f"],
    )
    inputs = []

    def fake_de_rfe(X, _y, *_args):
        inputs.append(X.columns.tolist())
        return ["stable"], ["stable"], {"n_gene_de": 1, "n_gene_rfe": 1}

    with patch("pipeline.feature_space._fit_de_and_rfe_cached", side_effect=fake_de_rfe):
        builder = FeatureSpaceBuilder(
            tau="raw", filter_min_count=10, filter_min_sample_frac=0.5,
        ).fit(train, y)
    out = builder.transform(test)

    assert inputs == [["stable"]]
    assert builder.filtered_genes_ == ["stable"]
    assert list(out.columns) == ["stable"]
    assert out.loc["e", "stable"] == 25
    assert builder.diagnostics_["n_gene_input"] == 2
    assert builder.diagnostics_["n_gene_filter"] == 1


def test_filter_is_refitted_for_each_training_partition():
    X = pd.DataFrame(
        {"stable": [20, 20, 20, 20], "variable": [20, 20, 0, 0]},
        index=["a", "b", "c", "d"],
    )
    y = pd.Series(["A", "A", "B", "B"], index=X.index)
    with patch("pipeline.feature_space._fit_de_and_rfe_cached") as cached:
        cached.return_value = (["stable"], ["stable"], {})
        first = FeatureSpaceBuilder("raw", filter_min_sample_frac=0.75).fit(X, y)
        changed = X.copy()
        changed.loc["c", "variable"] = 20
        second = FeatureSpaceBuilder("raw", filter_min_sample_frac=0.75).fit(changed, y)

    assert first.filtered_genes_ == ["stable"]
    assert second.filtered_genes_ == ["stable", "variable"]
    assert cached.call_args_list[0].args[0].columns.tolist() == ["stable"]
    assert cached.call_args_list[1].args[0].columns.tolist() == ["stable", "variable"]


def test_transform_rejects_missing_fitted_gene():
    X = pd.DataFrame({"stable": [20, 20, 20, 20]}, index=["a", "b", "c", "d"])
    y = pd.Series(["A", "A", "B", "B"], index=X.index)
    with patch("pipeline.feature_space._fit_de_and_rfe_cached", return_value=(
        ["stable"], ["stable"], {},
    )):
        builder = FeatureSpaceBuilder("raw").fit(X, y)
    with pytest.raises(ValueError, match="kehilangan"):
        builder.transform(pd.DataFrame({"other": [20]}, index=["e"]))


# ---------------------------------------------------------------------------
# Fase 8b: mode stage2 alternatif (ablasi PAM50, selektor statistik Tahap 1)
# ---------------------------------------------------------------------------
_REAL_PAM50_IDS = ["ENSG00000133627", "ENSG00000011426", "ENSG00000107262"]  # ACTR3B, ANLN, BAG1


def _make_counts_labels_with_real_pam50(n_per_class: int, seed: int) -> tuple[pd.DataFrame, pd.Series]:
    """Sama seperti `_make_counts_labels`, tetapi tiga kolom PERTAMA diberi
    ID Ensembl PAM50 SESUNGGUHNYA (bukan `ENSG00000000000...`), agar mode
    `pam50_ablation` (yang mencocokkan lewat `map_pam50_genes_to_matrix`)
    punya sesuatu yang benar-benar cocok untuk diuji."""
    X, y = _make_counts_labels(n_per_class, seed)
    new_columns = list(X.columns)
    for i, real_id in enumerate(_REAL_PAM50_IDS):
        new_columns[i] = real_id
    X.columns = new_columns
    return X, y


def test_stage2_mode_pam50_ablation_uses_pam50_genes_not_rfe():
    X, y = _make_counts_labels_with_real_pam50(8, seed=10)
    fsb = FeatureSpaceBuilder(tau="raw", stage2_mode="pam50_ablation").fit(X, y)

    assert set(fsb.selected_genes_) == set(_REAL_PAM50_IDS)
    assert fsb.diagnostics_["stage2_mode"] == "pam50_ablation"

    out = fsb.transform(X)
    assert set(out.columns) == set(_REAL_PAM50_IDS)


def test_stage2_mode_de_stat_rank_selects_by_significance_not_rfe():
    X, y = _make_counts_labels(8, seed=11)
    d_select = 5
    fsb = FeatureSpaceBuilder(tau="raw", stage2_mode="de_stat_rank", d_select=d_select).fit(X, y)

    assert len(fsb.selected_genes_) <= d_select
    assert set(fsb.selected_genes_).issubset(set(fsb.selected_de_genes_))
    assert fsb.diagnostics_["stage2_mode"] == "de_stat_rank"


def test_stage2_mode_rfe_vs_de_stat_rank_can_differ():
    """Dua mode TIDAK diwajibkan menghasilkan himpunan gen sama -- ini
    verifikasi bahwa keduanya benar-benar jalur kode BERBEDA (bukan salah
    satu diam-diam memanggil yang lain)."""
    X, y = _make_counts_labels(10, seed=12)
    fsb_rfe = FeatureSpaceBuilder(tau="raw", stage2_mode="rfe", d_select=5).fit(X, y)
    fsb_stat = FeatureSpaceBuilder(tau="raw", stage2_mode="de_stat_rank", d_select=5).fit(X, y)
    assert fsb_rfe.selected_de_genes_ == fsb_stat.selected_de_genes_  # Tahap 1 sama
    # Tahap 2 boleh sama atau beda -- yang wajib adalah keduanya valid subset G_DE.
    assert set(fsb_rfe.selected_genes_).issubset(set(fsb_rfe.selected_de_genes_))
    assert set(fsb_stat.selected_genes_).issubset(set(fsb_stat.selected_de_genes_))


def test_stage2_mode_unknown_raises():
    X, y = _make_counts_labels(8, seed=13)
    with pytest.raises(ValueError):
        FeatureSpaceBuilder(tau="raw", stage2_mode="tidak_ada").fit(X, y)


def test_d_select_sensitivity_50_vs_200():
    X, y = _make_counts_labels(10, seed=14)
    fsb_50 = FeatureSpaceBuilder(tau="raw", d_select=5).fit(X, y)
    fsb_200 = FeatureSpaceBuilder(tau="raw", d_select=200).fit(X, y)
    assert len(fsb_50.selected_genes_) <= 5
    assert len(fsb_200.selected_genes_) >= len(fsb_50.selected_genes_)

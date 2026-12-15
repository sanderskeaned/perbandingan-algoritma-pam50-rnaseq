"""Uji `pipeline/stats.py` (Fase 9). Data sintetis dengan efek/interaksi
tertanam SECARA EKSPLISIT, agar hasil uji statistik dapat diprediksi dan
diverifikasi (bukan menjalankan ulang 32x5xrho eksperimen nyata, yang
adalah pekerjaan Fase 8, bukan Fase 9)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pipeline.stats import (
    bootstrap_ci_paired_diff, friedman_omnibus_by_factor,
    interaction_permutation_test, kendall_tau_rank_correlation_across_transforms,
    luminal_ab_confusion_analysis, nadeau_bengio_corrected_ttest,
    plate_subtype_association_test, posthoc_conover_holm,
)

TAUS = ["vst", "log2_cpm", "median_ratio_log2", "raw"]
MODELS = ["svm", "rf", "knn", "mlp"]


def _make_scores_long(model_effect: dict, tau_effect: dict, noise_sigma: float, seed: int,
                       n_repeats: int = 2, n_outer: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for repeat in range(n_repeats):
        for outer_fold in range(n_outer):
            for tau in TAUS:
                for smote in [False, True]:
                    for model in MODELS:
                        value = 0.5 + model_effect.get(model, 0.0) + tau_effect.get(tau, 0.0)
                        value += rng.normal(0, noise_sigma)
                        rows.append({
                            "repeat": repeat, "outer_fold": outer_fold, "tau": tau,
                            "smote": smote, "model": model, "status": "selesai",
                            "metric": "f1_macro", "value": value,
                        })
    return pd.DataFrame(rows)


def test_friedman_detects_real_model_difference():
    df = _make_scores_long(
        model_effect={"svm": 0.30, "rf": 0.0, "knn": 0.0, "mlp": 0.0},
        tau_effect={}, noise_sigma=0.02, seed=1,
    )
    result = friedman_omnibus_by_factor(df, factor="model", metric="f1_macro")
    assert result["reject_h0_alpha_0.05"] is True
    assert 0.0 <= result["kendall_w"] <= 1.0
    assert result["k_levels"] == 4


def test_friedman_no_difference_when_no_effect():
    df = _make_scores_long(model_effect={}, tau_effect={}, noise_sigma=0.05, seed=2)
    result = friedman_omnibus_by_factor(df, factor="model", metric="f1_macro")
    assert result["p_value"] > 0.05


def test_friedman_raises_on_insufficient_data():
    df = pd.DataFrame(columns=["repeat", "outer_fold", "tau", "smote", "model", "status", "metric", "value"])
    with pytest.raises(ValueError):
        friedman_omnibus_by_factor(df, factor="model", metric="f1_macro")


def test_posthoc_conover_holm_shape_and_symmetry():
    df = _make_scores_long(
        model_effect={"svm": 0.30, "rf": 0.0, "knn": 0.0, "mlp": 0.0},
        tau_effect={}, noise_sigma=0.02, seed=3,
    )
    result = posthoc_conover_holm(df, factor="model", metric="f1_macro")
    assert set(result.index) == set(MODELS)
    assert set(result.columns) == set(MODELS)
    # p-values simetris (uji berpasangan)
    for a in MODELS:
        for b in MODELS:
            assert result.loc[a, b] == pytest.approx(result.loc[b, a], abs=1e-9)
    # svm vs yang lain harus signifikan (efek besar tertanam, noise kecil)
    assert result.loc["svm", "rf"] < 0.05


def test_kendall_tau_rank_correlation_perfect_agreement():
    """Efek model IDENTIK lintas tau -- peringkat model harus bertahan
    SEMPURNA (tau_b ~ 1) untuk setiap pasangan tau."""
    df = _make_scores_long(
        model_effect={"svm": 0.30, "rf": 0.20, "knn": 0.10, "mlp": 0.0},
        tau_effect={"vst": 0.05, "log2_cpm": -0.05, "median_ratio_log2": 0.0, "raw": -0.1},
        noise_sigma=0.001, seed=4,
    )
    result = kendall_tau_rank_correlation_across_transforms(df, metric="f1_macro")
    assert len(result) == 6  # C(4,2) pasangan tau
    assert (result["kendall_tau_b"] > 0.9).all()


def test_kendall_tau_rank_correlation_reversed_ranking():
    """Bangun data DUA tau dengan peringkat model TERBALIK persis --
    tau_b untuk pasangan itu harus dekat -1."""
    rng = np.random.default_rng(5)
    rows = []
    model_rank_a = {"svm": 0.30, "rf": 0.20, "knn": 0.10, "mlp": 0.0}
    model_rank_b = {"svm": 0.0, "rf": 0.10, "knn": 0.20, "mlp": 0.30}  # persis terbalik
    for repeat in range(3):
        for outer_fold in range(5):
            for model in MODELS:
                for tau_name, effects in [("tau_a", model_rank_a), ("tau_b", model_rank_b)]:
                    rows.append({
                        "repeat": repeat, "outer_fold": outer_fold, "tau": tau_name,
                        "smote": False, "model": model, "status": "selesai",
                        "metric": "f1_macro", "value": 0.5 + effects[model] + rng.normal(0, 0.001),
                    })
    df = pd.DataFrame(rows)
    result = kendall_tau_rank_correlation_across_transforms(df, metric="f1_macro")
    assert len(result) == 1
    assert result.iloc[0]["kendall_tau_b"] < -0.9


def test_interaction_permutation_test_detects_real_interaction():
    """svm secara khusus jauh lebih baik HANYA pada tau='vst' (interaksi
    nyata) -- statistik observasi harus melampaui hampir seluruh distribusi
    null (p kecil)."""
    rng = np.random.default_rng(6)
    rows = []
    for repeat in range(3):
        for outer_fold in range(5):
            for smote in [False, True]:
                for tau in TAUS:
                    for model in MODELS:
                        interaction_bonus = 0.35 if (tau == "vst" and model == "svm") else 0.0
                        value = 0.5 + interaction_bonus + rng.normal(0, 0.02)
                        rows.append({
                            "repeat": repeat, "outer_fold": outer_fold, "tau": tau,
                            "smote": smote, "model": model, "status": "selesai",
                            "metric": "f1_macro", "value": value,
                        })
    df = pd.DataFrame(rows)
    result = interaction_permutation_test(df, metric="f1_macro", n_resamples=300, seed=7)
    assert result["p_value"] < 0.05


def test_interaction_permutation_test_no_interaction_when_additive():
    """Efek tau dan model MURNI aditif (tanpa interaksi) -- statistik
    observasi seharusnya TIDAK menonjol dibanding null (p besar)."""
    df = _make_scores_long(
        model_effect={"svm": 0.2, "rf": 0.1, "knn": 0.0, "mlp": -0.1},
        tau_effect={"vst": 0.05, "log2_cpm": 0.0, "median_ratio_log2": -0.02, "raw": -0.05},
        noise_sigma=0.03, seed=8,
    )
    result = interaction_permutation_test(df, metric="f1_macro", n_resamples=300, seed=9)
    assert result["p_value"] > 0.05


def test_bootstrap_ci_paired_diff_contains_true_difference():
    rng = np.random.default_rng(10)
    n = 60
    x = rng.normal(0.70, 0.05, size=n)
    y = x - 0.10 + rng.normal(0, 0.01, size=n)  # x - y ~ 0.10 berpasangan
    result = bootstrap_ci_paired_diff(x, y, n_resamples=2000, seed=11)
    assert result["ci_low"] < 0.10 < result["ci_high"]


def test_bootstrap_ci_paired_diff_requires_equal_length():
    with pytest.raises(ValueError):
        bootstrap_ci_paired_diff(np.array([1, 2, 3]), np.array([1, 2]))


def test_nadeau_bengio_manual_calculation():
    diffs = np.array([0.05, 0.03, 0.07, 0.04, 0.06])
    n_train, n_test = 640, 160
    result = nadeau_bengio_corrected_ttest(diffs, n_train=n_train, n_test=n_test)

    j = len(diffs)
    mean_diff = np.mean(diffs)
    var_diff = np.var(diffs, ddof=1)
    corrected_var = var_diff * (1 / j + n_test / n_train)
    expected_t = mean_diff / np.sqrt(corrected_var)

    assert result["t_statistic"] == pytest.approx(expected_t, rel=1e-9)
    assert result["df"] == j - 1
    assert 0.0 <= result["p_value"] <= 1.0


def test_nadeau_bengio_zero_variance_zero_mean():
    diffs = np.array([0.05, 0.05, 0.05, 0.05])
    result = nadeau_bengio_corrected_ttest(diffs, n_train=640, n_test=160)
    assert result["corrected_variance"] == 0.0
    assert result["t_statistic"] == float("inf")


def test_nadeau_bengio_requires_at_least_two_diffs():
    with pytest.raises(ValueError):
        nadeau_bengio_corrected_ttest(np.array([0.05]), n_train=640, n_test=160)


def test_luminal_ab_confusion_analysis():
    classes = ["Luminal A", "Luminal B", "Basal-like", "HER2-enriched"]
    #                        LumA  LumB  Basal  HER2
    cm = np.array([
        [80,   15,    2,     3],   # LumA
        [12,   60,    1,     2],   # LumB
        [1,     0,   40,     1],   # Basal
        [0,     1,    1,    20],   # HER2
    ])
    result = luminal_ab_confusion_analysis(cm, classes)
    assert result["total_errors"] == (15 + 2 + 3 + 12 + 1 + 2 + 1 + 0 + 1 + 0 + 1 + 1)
    assert result["luma_lumb_errors"] == 15 + 12
    assert result["fraction_of_errors_luma_lumb"] == pytest.approx(27 / result["total_errors"])
    assert result["n_luma_lumb_observed"] == 100 + 75


def test_luminal_ab_confusion_analysis_shape_mismatch_raises():
    with pytest.raises(ValueError):
        luminal_ab_confusion_analysis(np.zeros((3, 3)), ["a", "b", "c", "d"])


def test_plate_subtype_association_no_association():
    """Plat ditugaskan ACAK terhadap kelas -- tidak boleh menolak H0
    independensi (p besar)."""
    rng = np.random.default_rng(20)
    n = 400
    classes = rng.choice(["Luminal A", "Luminal B", "Basal-like", "HER2-enriched"], size=n)
    plates = rng.choice([f"P{i}" for i in range(24)], size=n)
    sample_meta = pd.DataFrame({"pam50_4class": classes, "plate": plates})
    result = plate_subtype_association_test(sample_meta)
    assert result["reject_h0_alpha_0.05"] is False
    assert result["n_plates"] == 24


def test_plate_subtype_association_detects_real_confound():
    """Plat SANGAT berasosiasi dengan kelas (tiap plat hanya berisi satu
    kelas) -- harus menolak H0."""
    rows = []
    classes = ["Luminal A", "Luminal B", "Basal-like", "HER2-enriched"]
    for i, cls in enumerate(classes):
        for _ in range(50):
            rows.append({"pam50_4class": cls, "plate": f"P{i}"})
    sample_meta = pd.DataFrame(rows)
    result = plate_subtype_association_test(sample_meta)
    assert result["reject_h0_alpha_0.05"] is True

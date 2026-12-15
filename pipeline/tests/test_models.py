"""Uji `pipeline/models.py` (Fase 5).

Data sintetis kecil empat kelas -- DoD Fase 5 tidak menuntut data nyata di
sini (kisi model tidak bergantung pada kohort proyek)."""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.model_selection import GridSearchCV
from sklearn.neural_network import MLPClassifier

from pipeline.models import MODEL_GRIDS, fit_with_convergence_capture, n_iter_of

CLASSES = ["Luminal A", "Luminal B", "Basal-like", "HER2-enriched"]


def _make_xy(seed: int = 0, n_per_class: int = 15, n_features: int = 10):
    rng = np.random.default_rng(seed)
    n_total = n_per_class * len(CLASSES)
    X = rng.normal(size=(n_total, n_features))
    y = np.array([c for c in CLASSES for _ in range(n_per_class)])
    # sinyal nyata per kelas agar GridSearchCV punya sesuatu untuk dipilih
    for i, cls in enumerate(CLASSES):
        mask = y == cls
        X[mask, i % n_features] += 4.0
    return X, y


@pytest.mark.parametrize("model_name", ["svm", "rf", "knn", "mlp"])
def test_gridsearchcv_fits_and_predict_proba(model_name):
    X, y = _make_xy(seed=hash(model_name) % 1000)
    estimator, grid = MODEL_GRIDS[model_name]
    gscv = GridSearchCV(estimator, grid, cv=3, scoring="f1_macro", n_jobs=1)
    gscv.fit(X, y)

    assert hasattr(gscv.best_estimator_, "predict_proba"), (
        f"{model_name}: predict_proba tidak tersedia pada estimator terbaik"
    )
    proba = gscv.best_estimator_.predict_proba(X)
    assert proba.shape == (X.shape[0], len(CLASSES))
    # baris probabilitas harus berjumlah 1 (kontrak predict_proba)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)


def test_converged_true_when_no_warning():
    X, y = _make_xy(seed=42)
    estimator, _ = MODEL_GRIDS["mlp"]
    fitted, converged = fit_with_convergence_capture(estimator, X, y)
    assert converged is True, (
        "MLP dengan max_iter=500 dan data mudah ini seharusnya konvergen "
        "tanpa ConvergenceWarning"
    )


def test_converged_false_when_max_iter_too_small():
    """Paksa gagal konvergen: max_iter sangat kecil, early_stopping
    dimatikan (agar tidak berhenti 'normal' sebelum ConvergenceWarning
    sempat terlempar)."""
    X, y = _make_xy(seed=7, n_per_class=30)
    tiny_mlp = MLPClassifier(
        solver="adam", max_iter=1, early_stopping=False, random_state=42,
    )
    fitted, converged = fit_with_convergence_capture(tiny_mlp, X, y)
    assert converged is False, (
        "MLP dengan max_iter=1 seharusnya melempar ConvergenceWarning -- "
        "'converged' harus tertangkap False, bukan disimpulkan dari n_iter_"
    )


def test_n_iter_of_mlp():
    X, y = _make_xy(seed=1)
    estimator, _ = MODEL_GRIDS["mlp"]
    fitted, _ = fit_with_convergence_capture(estimator, X, y)
    n_iter = n_iter_of(fitted)
    assert n_iter is not None and n_iter > 0


def test_n_iter_of_svm_calibrated():
    """SVC.n_iter_ adalah larik (satu nilai per pasangan kelas OvO libsvm)
    -- n_iter_of harus mengambilnya dari dalam CalibratedClassifierCV dan
    meringkasnya jadi satu int, bukan melempar exception."""
    X, y = _make_xy(seed=2)
    estimator, _ = MODEL_GRIDS["svm"]
    fitted, _ = fit_with_convergence_capture(estimator, X, y)
    result = n_iter_of(fitted)
    assert result is not None and result > 0


def test_n_iter_of_rf_returns_none():
    X, y = _make_xy(seed=3)
    estimator, _ = MODEL_GRIDS["rf"]
    fitted, _ = fit_with_convergence_capture(estimator, X, y)
    assert n_iter_of(fitted) is None

"""Kisi model dan kalibrasi (PRD §4.6, rencana implementasi Fase 5).

`MODEL_GRIDS` memetakan nama model -> (estimator dasar, kisi hiperparameter).
Nilai kisi diimpor LANGSUNG dari `config.HYPERPARAM_GRIDS` -- tidak ditulis
ulang di sini (satu sumber kebenaran, `config.py`).

`fit_with_convergence_capture` membungkus `estimator.fit()` untuk menangkap
`ConvergenceWarning` MLP: dengan `early_stopping=True` (D10), `n_iter_ <
max_iter` TIDAK LAGI berarti gagal konvergen -- penghentian dini adalah
kondisi berhenti NORMAL (A-14 audit A). Definisi `converged` yang benar
adalah TIDAK ADA `ConvergenceWarning` terlempar selama fit(), bukan
membandingkan n_iter_ dengan max_iter.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

from pipeline import config

MODEL_GRIDS: dict[str, tuple[BaseEstimator, dict[str, list]]] = {
    "svm": (
        CalibratedClassifierCV(
            SVC(kernel="rbf", random_state=config.MASTER_SEED),
            cv=config.SVM_CALIBRATION_CV,
            ensemble=config.SVM_CALIBRATION_ENSEMBLE,
        ),
        config.HYPERPARAM_GRIDS["svm"],
    ),
    "rf": (
        RandomForestClassifier(random_state=config.MASTER_SEED, n_jobs=config.SKLEARN_N_JOBS),
        config.HYPERPARAM_GRIDS["rf"],
    ),
    "knn": (
        KNeighborsClassifier(),
        config.HYPERPARAM_GRIDS["knn"],
    ),
    "mlp": (
        MLPClassifier(**config.MLP_FIXED_PARAMS),
        config.HYPERPARAM_GRIDS["mlp"],
    ),
}


def fit_with_convergence_capture(estimator: BaseEstimator, X, y) -> tuple[BaseEstimator, bool]:
    """Pasang `estimator` pada (X, y), kembalikan (estimator terpasang,
    converged). `converged=True` bila TIDAK ADA `ConvergenceWarning`
    terlempar. Untuk model selain MLP (yang tidak pernah melempar warning
    ini), `converged` selalu True -- kolom `CellResult.converged` bermakna
    khusus untuk model MLP (PRD §4.6)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", category=ConvergenceWarning)
        estimator.fit(X, y)
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return estimator, converged


def _scalarize_n_iter(n_iter) -> int:
    """SVC.n_iter_ adalah larik (satu nilai per pasangan kelas OvO libsvm),
    sedangkan MLPClassifier.n_iter_ sudah skalar. Ambil maksimum agar
    keduanya sebanding sebagai satu angka ringkasan."""
    arr = np.asarray(n_iter)
    return int(arr.max()) if arr.ndim > 0 else int(arr)


def n_iter_of(estimator: BaseEstimator) -> int | None:
    """Ekstrak `n_iter_` bila ada (MLP telanjang, atau SVC di dalam
    `CalibratedClassifierCV.calibrated_classifiers_[i].estimator`). None
    untuk model tanpa konsep iterasi (RF, KNN)."""
    if hasattr(estimator, "n_iter_"):
        return _scalarize_n_iter(estimator.n_iter_)
    if hasattr(estimator, "calibrated_classifiers_"):
        inner = estimator.calibrated_classifiers_[0].estimator
        if hasattr(inner, "n_iter_"):
            return _scalarize_n_iter(inner.n_iter_)
    return None

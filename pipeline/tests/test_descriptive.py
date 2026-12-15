"""Check matched comparisons and honest coverage without fitting models."""

from __future__ import annotations

import json

import numpy as np
import pytest

from pipeline import config
from pipeline.reporting.descriptive import build_report


def _row(tmp_path, tau, smote, model, fold, cm):
    name = f"{fold}_{tau}_{smote}_{model}.json"
    path = tmp_path / name
    path.write_text(json.dumps({"classes": config.PAM50_CLASSES, "matrix": cm.tolist()}), encoding="utf-8")
    tp = np.diag(cm).astype(float)
    f1 = np.divide(2 * tp, cm.sum(axis=1) + cm.sum(axis=0), out=np.zeros(4), where=(cm.sum(axis=1) + cm.sum(axis=0)) > 0)
    return {
        "repeat": 0, "outer_fold": fold, "tau": tau, "smote": smote,
        "model": model, "status": "selesai", "metrics": {"f1_macro": float(f1.mean())},
        "n_test": int(cm.sum()), "confusion_matrix_path": name,
    }


def test_panels_and_contrasts_keep_matching_folds(tmp_path):
    perfect = np.diag([2, 2, 2, 2])
    imperfect = np.array([[1, 1, 0, 0], [0, 2, 0, 0], [0, 0, 2, 0], [0, 0, 0, 2]])
    rows = [
        _row(tmp_path, tau, smote, model, fold, perfect if fold == 0 else imperfect)
        for smote in config.SMOTE_LEVELS for model in config.MODEL_LEVELS
        for tau in config.TRANSFORM_LEVELS for fold in (0, 1)
    ]
    report = build_report(rows, tmp_path, n_repeats=1)
    assert len(report["panels"]) == 32
    assert len(report["transform_contrasts"]) == 48
    assert len(report["paired_deltas"]) == 96
    assert report["n_missing_cells"] == 96
    assert all(item["n_valid_pairs"] == 2 for item in report["transform_contrasts"])

    removed = next(row for row in rows if row["tau"] == "vst" and row["smote"] is False and row["model"] == "svm" and row["outer_fold"] == 1)
    partial = build_report([row for row in rows if row is not removed], tmp_path, n_repeats=1)
    affected = [x for x in partial["transform_contrasts"] if x["smote"] is False and x["model"] == "svm" and "vst" in (x["tau_a"], x["tau_b"])]
    assert len(affected) == 3
    assert all(item["n_valid_pairs"] == 1 for item in affected)
    assert partial["n_missing_cells"] == 97


def test_success_with_untraceable_metric_rejected(tmp_path):
    row = _row(tmp_path, "vst", False, "svm", 0, np.diag([2, 2, 2, 2]))
    row["metrics"]["f1_macro"] = 0.25
    with pytest.raises(ValueError, match="tidak cocok"):
        build_report([row], tmp_path, n_repeats=1)

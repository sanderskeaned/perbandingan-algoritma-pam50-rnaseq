"""Primary descriptive RM1/RM2 report from completed outer-fold cells.

This module never fits a model. It keeps S0/S1 separate and matches repeat and
outer fold before comparing transformations. Historical inferential analyses
remain in pipeline.run_stats for reference, outside the primary Colab flow.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline import config


def _key(row: dict) -> tuple:
    return (row["repeat"], row["outer_fold"], row["tau"], row["smote"], row["model"])


def _class_f1(matrix: np.ndarray) -> dict[str, float]:
    tp = np.diag(matrix).astype(float)
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    denom = support + predicted
    return {
        cls: float(2 * tp[i] / denom[i]) if denom[i] else 0.0
        for i, cls in enumerate(config.PAM50_CLASSES)
    }


def _load_confusion(results_dir: Path, row: dict) -> np.ndarray:
    relative = row.get("confusion_matrix_path")
    if not relative:
        raise ValueError(f"Sel sukses {_key(row)} tidak mempunyai confusion_matrix_path")
    path = (results_dir / relative).resolve()
    if not path.is_relative_to(results_dir.resolve()):
        raise ValueError(f"Jalur confusion keluar dari direktori run: {relative}")
    content = json.loads(path.read_text(encoding="utf-8"))
    classes = list(content["classes"])
    if set(classes) != set(config.PAM50_CLASSES) or len(classes) != len(config.PAM50_CLASSES):
        raise ValueError(f"Urutan/isi kelas confusion tidak sah: {path}")
    cm = np.asarray(content["matrix"], dtype=np.int64)
    if cm.shape != (len(classes), len(classes)) or (cm < 0).any():
        raise ValueError(f"Matriks confusion tidak sah: {path}")
    order = [classes.index(cls) for cls in config.PAM50_CLASSES]
    return cm[np.ix_(order, order)]


def build_report(rows: list[dict], results_dir: Path, *, n_repeats: int) -> dict:
    """Return traceable descriptive summaries, including incomplete coverage."""
    if n_repeats < 1:
        raise ValueError("n_repeats harus positif")
    keys = [_key(row) for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("Hasil mengandung kunci sel duplikat; periksa accepted attempts")
    expected = {
        (repeat, fold, tau, smote, model)
        for repeat in range(n_repeats)
        for fold in range(config.N_OUTER_FOLDS)
        for tau in config.TRANSFORM_LEVELS
        for smote in config.SMOTE_LEVELS
        for model in config.MODEL_LEVELS
    }
    unexpected = set(keys) - expected
    if unexpected:
        raise ValueError(f"Hasil berisi {len(unexpected)} kunci di luar protokol")

    by_key = {_key(row): row for row in rows}
    summaries: list[dict] = []
    paired_deltas: list[dict] = []
    contrasts: list[dict] = []
    n_missing = len(expected - set(keys))
    n_failed = sum(row["status"] != "selesai" for row in rows)

    for smote in config.SMOTE_LEVELS:
        for model in config.MODEL_LEVELS:
            for tau in config.TRANSFORM_LEVELS:
                selected = [
                    by_key[(repeat, fold, tau, smote, model)]
                    for repeat in range(n_repeats)
                    for fold in range(config.N_OUTER_FOLDS)
                    if (repeat, fold, tau, smote, model) in by_key
                ]
                successful = [row for row in selected if row["status"] == "selesai"]
                scores = []
                pooled = np.zeros((len(config.PAM50_CLASSES), len(config.PAM50_CLASSES)), dtype=np.int64)
                fold_class_f1 = []
                for row in successful:
                    score = row.get("metrics", {}).get(config.PRIMARY_METRIC)
                    if score is None or not np.isfinite(score):
                        raise ValueError(f"Sel sukses {_key(row)} tidak memiliki macro-F1 finite")
                    cm = _load_confusion(results_dir, row)
                    if cm.sum() != row["n_test"]:
                        raise ValueError(f"Jumlah pasien confusion tidak cocok untuk {_key(row)}")
                    f1_from_cm = float(np.mean(list(_class_f1(cm).values())))
                    if not np.isclose(float(score), f1_from_cm, rtol=0, atol=1e-10):
                        raise ValueError(f"Macro-F1 tidak cocok dengan confusion untuk {_key(row)}")
                    scores.append(float(score))
                    pooled += cm
                    fold_class_f1.append(_class_f1(cm))
                summaries.append({
                    "smote": smote, "model": model, "tau": tau,
                    "n_expected": n_repeats * config.N_OUTER_FOLDS,
                    "n_success": len(successful),
                    "n_failed": len(selected) - len(successful),
                    "n_missing": n_repeats * config.N_OUTER_FOLDS - len(selected),
                    "macro_f1_mean": float(np.mean(scores)) if scores else None,
                    "macro_f1_sd": float(np.std(scores, ddof=1)) if len(scores) > 1 else None,
                    "class_f1_fold_mean": {
                        cls: float(np.mean([f[cls] for f in fold_class_f1]))
                        for cls in config.PAM50_CLASSES
                    } if fold_class_f1 else None,
                    "class_f1_pooled": _class_f1(pooled) if fold_class_f1 else None,
                    "pooled_confusion": pooled.tolist() if fold_class_f1 else None,
                })

            for tau_a, tau_b in combinations(config.TRANSFORM_LEVELS, 2):
                deltas = []
                for repeat in range(n_repeats):
                    for fold in range(config.N_OUTER_FOLDS):
                        a = by_key.get((repeat, fold, tau_a, smote, model))
                        b = by_key.get((repeat, fold, tau_b, smote, model))
                        if not a or not b or a["status"] != "selesai" or b["status"] != "selesai":
                            continue
                        difference = float(a["metrics"][config.PRIMARY_METRIC] - b["metrics"][config.PRIMARY_METRIC])
                        if not np.isfinite(difference):
                            raise ValueError("Selisih berpasangan tidak finite")
                        paired_deltas.append({
                            "repeat": repeat, "outer_fold": fold, "smote": smote,
                            "model": model, "tau_a": tau_a, "tau_b": tau_b,
                            "delta_a_minus_b": difference,
                        })
                        deltas.append(difference)
                contrasts.append({
                    "smote": smote, "model": model, "tau_a": tau_a, "tau_b": tau_b,
                    "n_expected_pairs": n_repeats * config.N_OUTER_FOLDS,
                    "n_valid_pairs": len(deltas),
                    "delta_mean": float(np.mean(deltas)) if deltas else None,
                    "delta_sd": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else None,
                })

    return {
        "primary_metric": config.PRIMARY_METRIC,
        "n_expected_cells": len(expected),
        "n_success_cells": sum(row["status"] == "selesai" for row in rows),
        "n_failed_cells": n_failed,
        "n_missing_cells": n_missing,
        "complete": n_missing == 0 and n_failed == 0,
        "panels": summaries,
        "transform_contrasts": contrasts,
        "paired_deltas": paired_deltas,
        "interpretation_note": (
            "Mean/SD macro-F1 dihitung antar outer fold. F1 dari confusion gabungan "
            "berbeda dari mean F1 fold. Jika repeat digabung, pasien yang sama "
            "muncul kembali; jumlah pada confusion adalah kemunculan, bukan pasien unik."
        ),
    }


def main(results_dir: Path, *, n_repeats: int | None = None) -> dict:
    results_dir = Path(results_dir)
    rows_path = results_dir / "scores.jsonl"
    if not rows_path.is_file():
        raise FileNotFoundError(f"Hasil sel belum tersedia: {rows_path}")
    rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if n_repeats is None:
        manifest_path = results_dir / "run_manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            n_repeats = int(manifest["contract"]["n_repeats"])
        else:
            n_repeats = max((row["repeat"] for row in rows), default=-1) + 1
    report = build_report(rows, results_dir, n_repeats=n_repeats)
    out_dir = results_dir / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "descriptive_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    pd.DataFrame(report["panels"]).to_csv(out_dir / "panels.csv", index=False)
    pd.DataFrame(report["transform_contrasts"]).to_csv(out_dir / "transform_contrasts.csv", index=False)
    pd.DataFrame(report["paired_deltas"]).to_csv(out_dir / "paired_deltas.csv", index=False)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Laporan deskriptif primer RM1/RM2")
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--n-repeats", type=int)
    args = parser.parse_args()
    result = main(args.results_dir, n_repeats=args.n_repeats)
    print(json.dumps({k: result[k] for k in (
        "n_expected_cells", "n_success_cells", "n_failed_cells", "n_missing_cells", "complete"
    )}))

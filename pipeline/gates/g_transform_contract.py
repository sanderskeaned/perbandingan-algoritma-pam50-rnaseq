"""G-transform (PRD §6, Keras): kontrak transformasi luar-sampel pada data
NYATA -- regresi Fase 3 (`test_transforms.py`, data buatan) dijalankan ULANG
PENUH di sini dengan kohort proyek sesungguhnya, ukuran lipatan latih/uji
BERBEDA, keempat tau."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from pipeline.config import RESULTS_DIR, TRANSFORM_LEVELS
from pipeline.filtering import filter_genes_label_free
from pipeline.gates._common import record_gate_result
from pipeline.orchestrator import load_full_cohort
from pipeline.transforms import MedianRatioLog2Transform, TRANSFORMS

logger = logging.getLogger(__name__)


def _check_shape_contract(counts: pd.DataFrame, n_train: int, n_test: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(counts.index.values)
    train_idx, test_idx = idx[:n_train], idx[n_train:n_train + n_test]
    train, test = counts.loc[train_idx], counts.loc[test_idx]
    kept = filter_genes_label_free(train)
    train, test = train.loc[:, kept], test.loc[:, kept]

    results = {}
    for tau in TRANSFORM_LEVELS:
        t = TRANSFORMS[tau]().fit(train)
        out = t.transform(test)
        ok = ((out.shape == (n_test, train.shape[1])) and
              list(out.columns) == list(train.columns) and np.isfinite(out.values).all())
        results[tau] = {"ok": bool(ok), "shape": list(out.shape)}
    return results, train, test


def _check_manual_reproduction(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Reproduksi manual median-of-ratios+log2 pada DATA NYATA (kontrak B1)
    -- sama seperti `test_median_ratio_log2_manual_reproduction`, dijalankan
    di sini pada kohort proyek, bukan data buatan."""
    t = MedianRatioLog2Transform().fit(train)
    out = t.transform(test)

    logmeans, filtered = t.logmeans_, t.filtered_genes_
    with np.errstate(divide="ignore"):
        log_counts = np.log(test.values)
    filtered_mask = filtered.values
    log_ratios = log_counts[:, filtered_mask] - logmeans.values[filtered_mask]
    size_factors = np.exp(np.median(log_ratios, axis=1))
    expected = np.log2(test.values / size_factors[:, None] + 1)

    max_abs_diff = float(np.abs(out.values - expected).max())
    return {"max_abs_diff": max_abs_diff, "ok": bool(max_abs_diff < 1e-6)}


def _check_train_stable_after_test_seen(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    results = {}
    for tau in TRANSFORM_LEVELS:
        t = TRANSFORMS[tau]().fit(train)
        before = t.transform(train)
        _ = t.transform(test)
        after = t.transform(train)
        ok = (np.isfinite(before.values).all() and np.isfinite(after.values).all()
              and np.allclose(before.values, after.values))
        results[tau] = bool(ok)
    return results


def main() -> int:
    logging.basicConfig(level=logging.INFO)
    counts_full, labels, _pb = load_full_cohort()

    shape_results, train, test = _check_shape_contract(counts_full, n_train=500, n_test=173, seed=123)
    manual_repro = _check_manual_reproduction(train, test)
    stability = _check_train_stable_after_test_seen(train, test)

    all_shape_ok = all(r["ok"] for r in shape_results.values())
    all_stable_ok = all(stability.values())
    passed = all_shape_ok and manual_repro["ok"] and all_stable_ok

    details = {
        "n_genes_raw": counts_full.shape[1],
        "n_genes_train_filtered": train.shape[1],
        "shape_contract": shape_results,
        "manual_reproduction_median_ratio_log2": manual_repro,
        "train_stable_after_test_seen": stability,
    }
    record_gate_result("G-transform", passed, "Keras", details, RESULTS_DIR)
    print(f"[G-transform] lulus={passed}")
    print(f"  kontrak bentuk: {shape_results}")
    print(f"  reproduksi manual T3: {manual_repro}")
    print(f"  stabilitas latih pasca-uji: {stability}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

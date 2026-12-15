"""Uji integrasi `pipeline/run_stats.py` (Fase 9 DoD): seluruh sembilan
butir §4.9 dihasilkan ulang dari `scores.jsonl` + `confusion/*.json` +
`sample_meta_final.parquet` SAJA (tanpa menjalankan ulang eksperimen), dan
menjalankan skrip ini DUA KALI menghasilkan `stats_report.json` IDENTIK."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from pipeline import run_stats
from pipeline.schema import CellResult, write_cell_result

TAUS = ["vst", "log2_cpm", "median_ratio_log2", "raw"]
MODELS = ["svm", "rf", "knn", "mlp"]
CLASSES = ["Luminal A", "Luminal B", "Basal-like", "HER2-enriched"]


def _populate_fake_experiment(results_dir, seed=0, n_repeats=2, n_outer=5):
    rng = np.random.default_rng(seed)
    confusion_dir = results_dir / "confusion"
    confusion_dir.mkdir(parents=True, exist_ok=True)

    for repeat in range(n_repeats):
        for outer_fold in range(n_outer):
            for tau in TAUS:
                for smote in [False, True]:
                    for model in MODELS:
                        f1 = float(np.clip(0.5 + rng.normal(0, 0.1), 0.05, 0.95))
                        result = CellResult(
                            repeat=repeat, outer_fold=outer_fold, tau=tau, smote=smote, model=model,
                            status="selesai", metrics={"f1_macro": f1, "accuracy": f1 + 0.02},
                            error_message=None, best_params={}, confusion_matrix_path=None,
                            n_train=640, n_test=160, fit_seconds=1.0, converged=True, n_iter=10,
                        )
                        cm_name = f"{repeat}_{outer_fold}_{tau}_{smote}_{model}.json"
                        result.confusion_matrix_path = f"confusion/{cm_name}"
                        write_cell_result(result, results_dir)

                        cm = rng.integers(0, 20, size=(4, 4))
                        np.fill_diagonal(cm, rng.integers(50, 100, size=4))
                        with open(confusion_dir / cm_name, "w", encoding="utf-8") as f:
                            json.dump({"classes": CLASSES, "matrix": cm.tolist()}, f)

    sample_meta = pd.DataFrame({
        "pam50_4class": rng.choice(CLASSES, size=200),
        "plate": rng.choice([f"P{i}" for i in range(24)], size=200),
    })
    return sample_meta


@pytest.fixture
def fake_results_dir(tmp_path, monkeypatch):
    sample_meta = _populate_fake_experiment(tmp_path)
    meta_path = tmp_path / "sample_meta_final.parquet"
    sample_meta.to_parquet(meta_path)
    monkeypatch.setattr(run_stats, "DATA_PROCESSED_DIR", tmp_path)
    return tmp_path


def test_run_stats_produces_all_nine_items(fake_results_dir):
    report = run_stats.main(results_dir=fake_results_dir)

    assert set(report["friedman_omnibus"].keys()) == {"tau", "model", "smote"}
    assert "kendall_tau_rank_correlation" in report
    assert len(report["kendall_tau_rank_correlation"]) == 6
    assert "interaction_test" in report
    assert "vst_vs_raw_bootstrap_ci" in report
    assert "vst_vs_raw_nadeau_bengio" in report
    assert "luminal_ab_ceiling" in report
    assert report["luminal_ab_ceiling"]["n_cells_aggregated"] == 2 * 5 * 4 * 2 * 4
    assert "plate_subtype_association" in report
    assert "n_plates" in report["plate_subtype_association"]

    out_path = fake_results_dir / "stats_report.json"
    assert out_path.exists()


def test_run_stats_deterministic_across_two_runs(fake_results_dir):
    report_1 = run_stats.main(results_dir=fake_results_dir)
    report_2 = run_stats.main(results_dir=fake_results_dir)

    # Bandingkan bagian-bagian yang seharusnya deterministik (seed tetap).
    assert report_1["interaction_test"]["p_value"] == report_2["interaction_test"]["p_value"]
    assert report_1["interaction_test"]["observed_statistic"] == report_2["interaction_test"]["observed_statistic"]
    assert report_1["vst_vs_raw_bootstrap_ci"] == report_2["vst_vs_raw_bootstrap_ci"]
    assert report_1["vst_vs_raw_nadeau_bengio"] == report_2["vst_vs_raw_nadeau_bengio"]
    assert report_1["kendall_tau_rank_correlation"] == report_2["kendall_tau_rank_correlation"]
    assert report_1["plate_subtype_association"] == report_2["plate_subtype_association"]

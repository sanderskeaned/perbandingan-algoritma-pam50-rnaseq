"""Fast contract tests; these do not run paid or full-cohort model fits."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from pipeline.supplementary import (
    s1_label_filter_sensitivity as s1,
    s2_pam50_ablation as s2,
    s3_d_select_sensitivity as s3,
    s4_alternative_selector as s4,
)


@pytest.fixture
def miniature_cohort():
    ids = ["S1", "S2", "S3", "S4"]
    counts = pd.DataFrame(
        {"ENSG00000133627.1": [20, 20, 20, 20],
         "OTHER.1": [20, 20, 20, 20],
         "TEST_ONLY.1": [0, 0, 20, 20]}, index=ids,
    )
    labels = pd.Series(["Luminal A", "Luminal B", "Luminal A", "Luminal B"], index=ids)
    patients = pd.Series(["P1", "P2", "P3", "P4"], index=ids)
    return counts, labels, patients


def _patch_cohort(monkeypatch, module, cohort, root):
    monkeypatch.setattr(module, "RESULTS_DIR", root)
    monkeypatch.setattr(module, "load_full_cohort", lambda: cohort)
    monkeypatch.setattr(
        module, "build_outer_folds",
        lambda counts, labels, patients, seed: [(counts.index[:2], counts.index[2:])],
    )


def test_s1_uses_raw_universe_and_keeps_each_invocation(monkeypatch, tmp_path, miniature_cohort):
    _patch_cohort(monkeypatch, s1, miniature_cohort, tmp_path)
    first = s1.main()
    second = s1.main()

    assert first["n_raw_input_genes"] == 3
    assert first["n_genes_label_free"] == 2
    assert first["partition"]["n_train"] == 2
    assert second == first
    summaries = list((tmp_path / "sensitivity" / "s1_label_filter_sensitivity").glob("*/summary.json"))
    assert len(summaries) == 2


def test_s2_is_pam50_only_baseline_and_preserves_old_scratch(
    monkeypatch, tmp_path, miniature_cohort,
):
    _patch_cohort(monkeypatch, s2, miniature_cohort, tmp_path)
    old_scratch = tmp_path / "gates_scratch" / "s2_pam50_ablation"
    old_scratch.mkdir(parents=True)
    marker = old_scratch / "keep.txt"
    marker.write_text("historical", encoding="utf-8")
    modes = []

    def fake_run_cell(*args, **kwargs):
        modes.append(kwargs["stage2_mode"])
        score = 0.8 if kwargs["stage2_mode"] == "rfe" else 0.7
        return SimpleNamespace(status="selesai", metrics={"f1_macro": score})

    monkeypatch.setattr(s2, "run_cell", fake_run_cell)
    summary = s2.main()
    assert modes == ["rfe", "pam50_ablation"]
    assert summary["pam50_only_feature_set"]["n_mapped_after_train_filter"] == 1
    assert summary["f1_macro_difference_rfe_minus_pam50_only"] == pytest.approx(0.1)
    assert "not an ablation removing PAM50 genes" in summary["scope"]
    assert marker.read_text(encoding="utf-8") == "historical"
    outputs = list((tmp_path / "sensitivity" / "s2_pam50_only_baseline").glob("*/summary.json"))
    assert len(outputs) == 1
    assert json.loads(outputs[0].read_text(encoding="utf-8"))["pam50_only_baseline"]["status"] == "selesai"


def test_s2_failure_retains_evidence_and_exits_nonzero(monkeypatch, tmp_path, miniature_cohort):
    _patch_cohort(monkeypatch, s2, miniature_cohort, tmp_path)
    monkeypatch.setattr(
        s2, "run_cell",
        lambda *args, **kwargs: SimpleNamespace(status="gagal", metrics=None),
    )
    with pytest.raises(RuntimeError, match="tidak lengkap"):
        s2.main()
    summaries = list((tmp_path / "sensitivity" / "s2_pam50_only_baseline").glob("*/summary.json"))
    assert len(summaries) == 1
    assert json.loads(summaries[0].read_text(encoding="utf-8"))["pam50_only_baseline"]["status"] == "gagal"


@pytest.mark.parametrize("module,name", [
    (s3, "s3_d_select_sensitivity"),
    (s4, "s4_alternative_selector"),
])
def test_other_sensitivity_runs_write_unique_summaries(
    monkeypatch, tmp_path, miniature_cohort, module, name,
):
    _patch_cohort(monkeypatch, module, miniature_cohort, tmp_path)
    monkeypatch.setattr(
        module, "run_cell",
        lambda *args, **kwargs: SimpleNamespace(status="selesai", metrics={"f1_macro": 0.5}),
    )
    module.main()
    module.main()
    assert len(list((tmp_path / "sensitivity" / name).glob("*/summary.json"))) == 2

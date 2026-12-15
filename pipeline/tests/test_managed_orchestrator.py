"""Managed run preflight and gate approval without a paid model fit."""
from __future__ import annotations

import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pipeline import config, orchestrator
from pipeline.execution import load_manifest


def _small_cohort():
    names = [f"S{i:03d}" for i in range(60)]
    labels = pd.Series(
        np.repeat(config.PAM50_CLASSES, 15), index=names, name="pam50_4class"
    )
    counts = pd.DataFrame(
        np.ones((60, 2), dtype=np.int64), index=names,
        columns=["ENSG00000000001", "ENSG00000000002"],
    )
    patients = pd.Series([f"P{i:03d}" for i in range(60)], index=names)
    return counts, labels, patients


def test_preflight_is_stable_and_does_not_fit_or_touch_old_results(tmp_path, monkeypatch):
    cohort = _small_cohort()
    monkeypatch.setattr(orchestrator, "load_full_cohort", lambda: cohort)
    inputs = {}
    for name in ("counts", "labels", "sample_meta", "gene_meta"):
        path = tmp_path / f"{name}.dat"
        path.write_bytes(name.encode())
        inputs[name] = path
    monkeypatch.setattr(orchestrator, "_input_paths", lambda: inputs)
    root = tmp_path / "fresh_results"

    first = orchestrator.main(n_repeats=1, results_dir=root, preflight=True)
    second = orchestrator.main(n_repeats=1, results_dir=root, preflight=True)
    assert first == second
    assert load_manifest(first["run_dir"])["run_id"] == first["run_id"]
    assert len(list((root / "runs").iterdir())) == 1
    assert not (root / "env.json").exists()
    assert not (root / "scores.jsonl").exists()
    assert not (tmp_path / "results").exists()
    splits = load_manifest(first["run_dir"])["splits"]
    assert len(splits) == 1 and len(splits[0]["outer"]) == 5
    for fold in splits[0]["outer"]:
        assert set(fold["train_sample_ids"]).isdisjoint(fold["test_sample_ids"])
        for inner in fold["inner"]:
            assert set(inner["train_sample_ids"]).isdisjoint(inner["validation_sample_ids"])

    with pytest.raises(RuntimeError, match="Gerbang validasi belum"):
        orchestrator.main(n_repeats=1, results_dir=root)


def test_gate_approval_must_match_run_and_session(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    report = {
        "run_fingerprint": "correct",
        "gate_session_id": "session-1",
        "ringkasan": {
            "run_fingerprint": "correct", "gate_session_id": "session-1",
            "fase_8_diizinkan": True, "semua_gerbang_keras_lulus": True,
        },
        "gates": {name: {
            "lulus": True, "run_fingerprint": "correct", "gate_session_id": "session-1",
        } for name in (
            "G-smoke", "G-transform", "G-label-acak", "G-cache-versi",
            "G-cache-jumlah-DE", "G-cache-jumlah-partisi", "G-benchmark",
        )},
    }
    path = run_dir / "gate_report.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    orchestrator._check_gate_approval(run_dir, "correct")
    with pytest.raises(RuntimeError, match="tidak sah"):
        orchestrator._check_gate_approval(run_dir, "changed-code")
    report["gates"]["G-benchmark"]["gate_session_id"] = "older-session"
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(RuntimeError, match="G-benchmark"):
        orchestrator._check_gate_approval(run_dir, "correct")


def test_cached_cohort_rejects_disagreement_between_label_sources(tmp_path, monkeypatch):
    counts, labels, patients = _small_cohort()
    monkeypatch.setattr(config, "DATA_PROCESSED_DIR", tmp_path)
    counts.to_parquet(tmp_path / "counts_raw_n800.parquet")
    labels.to_frame().to_parquet(tmp_path / "labels_n800.parquet")
    sample_meta = pd.DataFrame({
        "sample_barcode": counts.index, "patient_barcode": patients.to_numpy(),
        "pam50_4class": labels.to_numpy(),
    })
    sample_meta.to_parquet(tmp_path / "sample_meta_final.parquet")
    pd.DataFrame({"gene_id": counts.columns}).to_parquet(tmp_path / "gene_meta_n800.parquet")
    orchestrator.load_full_cohort()
    sample_meta.loc[0, "pam50_4class"] = "wrong"
    sample_meta.to_parquet(tmp_path / "sample_meta_final.parquet")
    with pytest.raises(ValueError, match="Label parquet"):
        orchestrator.load_full_cohort()


def test_corrupt_gene_file_is_archived_and_regenerated_before_resume(tmp_path, monkeypatch):
    counts, labels, patients = _small_cohort()
    monkeypatch.setattr(orchestrator, "load_full_cohort", lambda: (counts, labels, patients))
    inputs = {}
    for name in ("counts", "labels", "sample_meta", "gene_meta"):
        path = tmp_path / f"{name}.dat"
        path.write_bytes(name.encode())
        inputs[name] = path
    monkeypatch.setattr(orchestrator, "_input_paths", lambda: inputs)
    info = orchestrator.main(n_repeats=1, results_dir=tmp_path / "fresh", preflight=True)
    run_dir = Path(info["run_dir"])
    genes_dir = run_dir / "genes"
    genes_dir.mkdir()
    (genes_dir / "0_0.json").write_text('{"truncated":', encoding="utf-8")
    assert orchestrator.status_summary(run_dir=run_dir)["invalid_gene_diagnostics"]
    calls = []

    def fake_diagnostics(repeat, fold, X_train, y_train, results_dir):
        calls.append(fold)
        gene = str(X_train.columns[0])
        digest = hashlib.sha256(gene.encode("utf-8")).hexdigest()
        partitions = orchestrator.compute_inner_partitions(X_train, y_train)
        partitions.append(("outer_full", X_train, y_train))
        entries = [{
            "partisi": name, "run_id": info["run_id"],
            "train_sample_ids": [str(x) for x in X_part.index],
            "n_gene_input": X_part.shape[1], "n_gene_filter": 1,
            "filtered_genes": [gene], "selected_de_genes": [gene],
            "selected_genes": [gene], "selected_genes_sha256": digest,
            "n_gene_de": 1, "n_gene_rfe": 1,
            "de_diagnostics": {"stage2_mode": "rfe"},
        } for name, X_part, _y_part in partitions]
        (results_dir / "genes" / f"{repeat}_{fold}.json").write_text(
            json.dumps(entries), encoding="utf-8",
        )
        return entries

    monkeypatch.setattr(orchestrator, "write_genes_diagnostics", fake_diagnostics)
    orchestrator.run_repeat(0, counts, labels, patients, run_dir, cells=[])
    assert calls == [0, 1, 2, 3, 4]
    assert len(list((run_dir / "genes_invalid").glob("0_0_*.json"))) == 1
    assert not orchestrator.status_summary(run_dir=run_dir)["invalid_gene_diagnostics"]
    orchestrator.run_repeat(0, counts, labels, patients, run_dir, cells=[])
    assert calls == [0, 1, 2, 3, 4]

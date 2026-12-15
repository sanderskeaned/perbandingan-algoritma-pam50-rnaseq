"""Isolated regression tests for immutable run state and resume decisions."""
from __future__ import annotations

import json
import hashlib
import shutil
from pathlib import Path

import pytest

from pipeline.execution import (
    RunAlreadyActive, RunLock, accepted_results, cell_state, commit_cell,
    default_code_paths,
    initialize_run, latest_valid_generation, load_manifest, publish_snapshot,
    rebuild_scores_jsonl, record_session, restore_snapshot, run_is_locked,
    status_summary, verify_attempt,
)


@pytest.fixture
def run(tmp_path: Path):
    source = Path(__file__).resolve().parents[1] / "execution" / "identity.py"
    counts = tmp_path / "counts.parquet"
    counts.write_bytes(b"synthetic fixed input")
    config = {
        "n_outer_folds": 1, "transform_levels": ["raw"],
        "smote_levels": [False], "model_levels": ["rf"],
        "master_seed": 42,
    }
    context = initialize_run(
        tmp_path / "results", n_repeats=1,
        input_paths={"counts": counts},
        split_payload={"repeat": 0, "train": ["a"], "test": ["b"]},
        config_payload=config, code_paths=[source],
    )
    return context, counts, config, source


def _row(status: str = "selesai") -> dict:
    return {
        "repeat": 0, "outer_fold": 0, "tau": "raw", "smote": False,
        "model": "rf", "status": status,
        "metrics": {"f1_macro": 0.75} if status == "selesai" else None,
        "error_message": None if status == "selesai" else "injected failure",
        "best_params": {}, "confusion_matrix_path": None,
        "n_train": 1, "n_test": 1, "fit_seconds": 0.1,
        "converged": None, "n_iter": None,
    }


def _success_artifacts() -> dict:
    return {
        "predictions.json": [{"sample_id": "b", "y_true": "A", "y_pred": "A"}],
        "confusion.json": {"classes": ["A"], "matrix": [[1]]},
        "diagnostics.json": {"selected_genes": ["gene1"]},
    }


def test_run_identity_is_immutable_and_session_is_separate(run, tmp_path):
    context, counts, config, source = run
    again = initialize_run(
        tmp_path / "results", n_repeats=1, input_paths={"counts": counts},
        split_payload={"repeat": 0, "train": ["a"], "test": ["b"]},
        config_payload=config, code_paths=[source],
    )
    assert again.path == context.path
    first = record_session(context.path, {"workers": 2})
    second = record_session(context.path, {"workers": 4})
    assert first != second
    assert load_manifest(context.path) == context.manifest
    counts.write_bytes(b"changed input")
    changed = initialize_run(
        tmp_path / "results", n_repeats=1, input_paths={"counts": counts},
        split_payload={"repeat": 0, "train": ["a"], "test": ["b"]},
        config_payload=config, code_paths=[source],
    )
    assert changed.run_id != context.run_id
    assert context.path.exists()


def test_failed_attempt_can_retry_and_only_success_counts_complete(run):
    context, *_ = run
    key = (0, 0, "raw", False, "rf")
    assert status_summary(run_dir=context.path)["pending"] == 1
    failure = commit_cell(context.path, _row("gagal"), {})
    assert verify_attempt(failure, context.run_id)["status"] == "gagal"
    assert cell_state(key, context.path) == "failed"
    assert status_summary(run_dir=context.path)["local_complete"] is False
    with pytest.raises(ValueError, match="requires"):
        commit_cell(context.path, _row(), {"confusion.json": {}})
    success = commit_cell(context.path, _row(), _success_artifacts())
    assert success.name == "attempt_0002"
    summary = status_summary(run_dir=context.path)
    assert summary["succeeded"] == 1
    assert summary["failed"] == 0
    assert summary["local_complete"] is True
    rows = accepted_results(context.path)
    assert len(rows) == 1 and rows[0]["status"] == "selesai"
    rebuild_scores_jsonl(context.path)
    assert json.loads((context.path / "scores.jsonl").read_text(encoding="utf-8"))["status"] == "selesai"


def test_corrupt_attempt_never_becomes_completed(run):
    context, *_ = run
    path = commit_cell(context.path, _row(), _success_artifacts())
    (path / "predictions.json").write_text("tampered", encoding="utf-8")
    summary = status_summary(run_dir=context.path)
    assert summary["pending"] == 1
    assert summary["local_complete"] is False
    assert summary["invalid_attempts"]


def test_interrupted_staging_attempt_is_visible_but_retryable(run, tmp_path):
    context, *_ = run
    key = (0, 0, "raw", False, "rf")
    staging = (context.path / "cells" / "r000" / "f000" / "raw" /
               "S0" / "rf" / "attempt_0001.incomplete")
    staging.mkdir(parents=True)
    (staging / "result.json").write_text('{"partial":', encoding="utf-8")
    summary = status_summary(run_dir=context.path)
    assert summary["pending"] == 1
    assert summary["invalid_attempts"] == []
    assert summary["interrupted_attempts"] == [staging.relative_to(context.path).as_posix()]
    assert cell_state(key, context.path) == "pending"
    snapshot = publish_snapshot(context.path, tmp_path / "drive")
    marker = json.loads((snapshot / "snapshot.json").read_text(encoding="utf-8"))
    assert all(".incomplete" not in name for name in marker["files"])
    committed = commit_cell(context.path, _row(), _success_artifacts())
    assert committed.name == "attempt_0002"
    assert status_summary(run_dir=context.path)["local_complete"] is True


def test_nonfinite_candidate_diagnostics_use_strict_json_null(run):
    context, *_ = run
    artifacts = _success_artifacts()
    artifacts["search_diagnostics.json"] = {"other_candidate_score": float("nan")}
    attempt = commit_cell(context.path, _row(), artifacts)
    content = (attempt / "search_diagnostics.json").read_text(encoding="utf-8")
    assert "NaN" not in content
    assert json.loads(content)["other_candidate_score"] is None
    assert verify_attempt(attempt, context.run_id)["status"] == "selesai"


def test_process_lock_is_exclusive_and_released(run):
    context, *_ = run
    with RunLock(context.path):
        assert run_is_locked(context.path) is True
        with pytest.raises(RunAlreadyActive):
            with RunLock(context.path):
                pass
    assert run_is_locked(context.path) is False


def test_snapshot_fallback_and_restore_never_overwrite(run, tmp_path):
    context, *_ = run
    commit_cell(context.path, _row(), _success_artifacts())
    snapshot_root = tmp_path / "drive"
    older = publish_snapshot(context.path, snapshot_root)
    record_session(context.path, {"workers": 2})
    newer = publish_snapshot(context.path, snapshot_root)
    (newer / "snapshot.json").write_text("corrupt", encoding="utf-8")
    assert latest_valid_generation(snapshot_root, context.run_id) == older
    restored = restore_snapshot(snapshot_root, context.run_id, tmp_path / "new_vm" / context.run_id)
    assert load_manifest(restored)["run_id"] == context.run_id
    assert status_summary(run_dir=restored)["local_complete"] is True
    with pytest.raises(FileExistsError):
        restore_snapshot(snapshot_root, context.run_id, restored)


def test_snapshot_reuses_blobs_and_falls_back_when_new_blob_is_corrupt(run, tmp_path):
    context, *_ = run
    commit_cell(context.path, _row(), _success_artifacts())
    rebuild_scores_jsonl(context.path)
    snapshot_root = tmp_path / "drive"
    first = publish_snapshot(context.path, snapshot_root)
    first_marker = json.loads((first / "snapshot.json").read_text(encoding="utf-8"))
    assert first_marker["schema_version"] == 2
    assert "scores.jsonl" not in first_marker["files"]
    blob_root = snapshot_root / context.run_id / "blobs"
    first_blobs = {path for path in blob_root.rglob("*") if path.is_file()}

    same = publish_snapshot(context.path, snapshot_root)
    same_marker = json.loads((same / "snapshot.json").read_text(encoding="utf-8"))
    assert set(same_marker["files"]) == set(first_marker["files"])
    assert all(
        same_marker["files"][name]["sha256"] == first_marker["files"][name]["sha256"]
        and same_marker["files"][name]["blob"] != first_marker["files"][name]["blob"]
        for name in first_marker["files"]
    )
    assert {path for path in blob_root.rglob("*") if path.is_file()} == first_blobs

    record_session(context.path, {"workers": 2})
    newer = publish_snapshot(context.path, snapshot_root)
    newer_marker = json.loads((newer / "snapshot.json").read_text(encoding="utf-8"))
    added = set(newer_marker["files"]) - set(first_marker["files"])
    assert len(added) == 1 and next(iter(added)).startswith("sessions/")
    assert len({path for path in blob_root.rglob("*") if path.is_file()} - first_blobs) == 2
    # Damage a blob shared by the first and third generations. The middle
    # generation references the other replica and stays fully restorable.
    new_blob = snapshot_root / context.run_id / newer_marker["files"]["run_manifest.json"]["blob"]
    new_blob.write_bytes(b"corrupt")
    assert latest_valid_generation(snapshot_root, context.run_id) == same
    restored = restore_snapshot(snapshot_root, context.run_id, tmp_path / "restored")
    assert status_summary(run_dir=restored)["local_complete"] is True
    assert json.loads((restored / "scores.jsonl").read_text(encoding="utf-8"))["status"] == "selesai"


def test_fingerprint_includes_validation_and_gate_code():
    paths = {path.as_posix() for path in default_code_paths()}
    assert any(path.endswith("/pipeline/validation.py") for path in paths)
    assert any(path.endswith("/pipeline/gates/run_all.py") for path in paths)
    assert any(path.endswith("/pipeline/reporting/descriptive.py") for path in paths)


def test_snapshot_skips_gate_scratch_and_logs_but_keeps_gate_evidence(run, tmp_path):
    context, *_ = run
    (context.path / "gate_report.json").write_text('{"ok": true}', encoding="utf-8")
    (context.path / "gate_reports").mkdir()
    (context.path / "gate_reports" / "session.json").write_text('{"ok": true}', encoding="utf-8")
    (context.path / "gates_scratch").mkdir()
    (context.path / "gates_scratch" / "large.bin").write_bytes(b"x" * 1000)
    (context.path / "orchestrator.log").write_text("temporary output", encoding="utf-8")
    marker = json.loads((publish_snapshot(context.path, tmp_path / "drive") / "snapshot.json").read_text(encoding="utf-8"))
    assert "gate_report.json" in marker["files"]
    assert "gate_reports/session.json" in marker["files"]
    assert "gates_scratch/large.bin" not in marker["files"]
    assert "orchestrator.log" not in marker["files"]


def test_restore_accepts_existing_full_copy_schema_one_generation(run, tmp_path):
    context, *_ = run
    commit_cell(context.path, _row(), _success_artifacts())
    generation = tmp_path / "drive" / context.run_id / "generations" / "generation_legacy"
    shutil.copytree(context.path, generation)
    files = {
        path.relative_to(generation).as_posix(): {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "size": path.stat().st_size,
        }
        for path in generation.rglob("*") if path.is_file()
    }
    (generation / "snapshot.json").write_text(
        json.dumps({"schema_version": 1, "run_id": context.run_id, "files": files}),
        encoding="utf-8",
    )
    restored = restore_snapshot(tmp_path / "drive", context.run_id, tmp_path / "legacy_restored")
    assert status_summary(run_dir=restored)["local_complete"] is True

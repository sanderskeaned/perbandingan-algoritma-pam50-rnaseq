"""Uji `pipeline/schema.py` (Fase 6)."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from pipeline.schema import (
    CellResult, build_scores_parquet, cell_already_done,
    confusion_matrix_filename, genes_filename, outer_fold_cells_done,
    write_cell_result,
)


def _make_result(repeat, outer_fold, tau, smote, model, status="selesai") -> CellResult:
    if status == "selesai":
        return CellResult(
            repeat=repeat, outer_fold=outer_fold, tau=tau, smote=smote, model=model,
            status="selesai", metrics={"f1_macro": 0.75, "accuracy": 0.80},
            error_message=None, best_params={"C": 1.0}, confusion_matrix_path="dummy.json",
            n_train=100, n_test=25, fit_seconds=1.23, converged=True, n_iter=42,
        )
    return CellResult(
        repeat=repeat, outer_fold=outer_fold, tau=tau, smote=smote, model=model,
        status="gagal", metrics=None, error_message="SMOTE gagal: kelas terlalu kecil",
        best_params=None, confusion_matrix_path=None,
        n_train=100, n_test=25, fit_seconds=0.5, converged=None, n_iter=None,
    )


@pytest.fixture
def results_dir(tmp_path):
    return tmp_path


def test_write_and_reload_five_cells(results_dir):
    results = [
        _make_result(0, 0, "vst", False, "svm"),
        _make_result(0, 0, "vst", True, "rf"),
        _make_result(0, 1, "log2_cpm", False, "knn"),
        _make_result(0, 1, "raw", True, "mlp"),
        _make_result(0, 2, "median_ratio_log2", False, "svm", status="gagal"),
    ]
    for r in results:
        write_cell_result(r, results_dir)

    scores_path = results_dir / "scores.jsonl"
    assert scores_path.exists()
    lines = scores_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 5

    rows = [json.loads(l) for l in lines]
    statuses = [r["status"] for r in rows]
    assert statuses.count("selesai") == 4
    assert statuses.count("gagal") == 1


def test_idempotent_write_no_duplicate(results_dir):
    r = _make_result(1, 0, "vst", False, "svm")
    write_cell_result(r, results_dir)
    write_cell_result(r, results_dir)  # sama persis, tulis ulang -- tidak boleh duplikat

    lines = (results_dir / "scores.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1


def test_cell_already_done(results_dir):
    r = _make_result(2, 0, "raw", True, "knn")
    assert cell_already_done(r.key(), results_dir) is False
    write_cell_result(r, results_dir)
    assert cell_already_done(r.key(), results_dir) is True
    # sel gagal juga terhitung "sudah dicoba" -- tidak diulang otomatis
    r_gagal = _make_result(2, 1, "raw", True, "knn", status="gagal")
    write_cell_result(r_gagal, results_dir)
    assert cell_already_done(r_gagal.key(), results_dir) is True


def test_outer_fold_cells_done_false_when_incomplete(results_dir):
    cells = [("vst", False, "svm"), ("raw", True, "rf")]
    assert outer_fold_cells_done(0, 0, cells, results_dir) is False
    write_cell_result(_make_result(0, 0, "vst", False, "svm"), results_dir)
    # hanya SATU dari dua sel tercatat -- masih belum selesai
    assert outer_fold_cells_done(0, 0, cells, results_dir) is False


def test_outer_fold_cells_done_true_when_all_recorded(results_dir):
    cells = [("vst", False, "svm"), ("raw", True, "rf")]
    write_cell_result(_make_result(0, 0, "vst", False, "svm"), results_dir)
    write_cell_result(_make_result(0, 0, "raw", True, "rf", status="gagal"), results_dir)
    # sel gagal TETAP terhitung "sudah dicoba" (sama seperti cell_already_done)
    assert outer_fold_cells_done(0, 0, cells, results_dir) is True


def test_outer_fold_cells_done_does_not_leak_across_folds(results_dir):
    """Sel milik (repeat, outer_fold) LAIN tidak boleh membuat lipatan ini
    dianggap selesai -- regresi kunci komposit yang salah."""
    cells = [("vst", False, "svm")]
    write_cell_result(_make_result(0, 0, "vst", False, "svm"), results_dir)  # lipatan 0
    assert outer_fold_cells_done(0, 0, cells, results_dir) is True
    assert outer_fold_cells_done(0, 1, cells, results_dir) is False  # lipatan LAIN, belum ada apa pun
    assert outer_fold_cells_done(1, 0, cells, results_dir) is False  # repeat LAIN, belum ada apa pun


def test_build_scores_parquet_long_format(results_dir):
    results = [
        _make_result(0, 0, "vst", False, "svm"),
        _make_result(0, 0, "vst", True, "rf"),
        _make_result(0, 1, "log2_cpm", False, "knn"),
        _make_result(0, 1, "raw", True, "mlp"),
        _make_result(0, 2, "median_ratio_log2", False, "svm", status="gagal"),
    ]
    for r in results:
        write_cell_result(r, results_dir)

    df = build_scores_parquet(results_dir)
    assert (results_dir / "scores.parquet").exists()

    # 4 sel sukses x 2 metrik (f1_macro, accuracy) + 1 sel gagal x 1 baris kosong
    assert len(df) == 4 * 2 + 1
    assert set(df.columns) >= {
        "repeat", "outer_fold", "tau", "smote", "model", "status",
        "metric", "value", "best_params", "n_train", "n_test",
        "fit_seconds", "converged", "n_iter", "error_message",
        "confusion_matrix_path",
    }

    gagal_rows = df[df["status"] == "gagal"]
    assert len(gagal_rows) == 1
    assert pd.isna(gagal_rows.iloc[0]["metric"])

    f1_rows = df[df["metric"] == "f1_macro"]
    assert len(f1_rows) == 4
    assert (f1_rows["value"] == 0.75).all()


def test_build_scores_parquet_handles_empty_best_params(results_dir):
    """Regresi: `best_params={}` (dict struct tanpa field) membuat pyarrow
    gagal menulis Parquet langsung (ArrowNotImplementedError) -- ditemukan
    lewat `test_run_stats.py`. `build_scores_parquet` harus menyerialisasi
    `best_params` ke string JSON, bukan menyerahkannya mentah ke pyarrow."""
    r = _make_result(0, 0, "raw", False, "rf")
    r.best_params = {}  # dict KOSONG -- pemicu bug asli
    write_cell_result(r, results_dir)

    df = build_scores_parquet(results_dir)  # tidak boleh melempar ArrowNotImplementedError
    assert (results_dir / "scores.parquet").exists()
    assert df.iloc[0]["best_params"] == "{}"


def test_build_scores_parquet_missing_file_raises(results_dir):
    with pytest.raises(FileNotFoundError):
        build_scores_parquet(results_dir)


def test_confusion_and_genes_filenames():
    assert confusion_matrix_filename(1, 2, "vst", True, "svm") == "1_2_vst_True_svm.json"
    assert genes_filename(1, 2) == "1_2.json"

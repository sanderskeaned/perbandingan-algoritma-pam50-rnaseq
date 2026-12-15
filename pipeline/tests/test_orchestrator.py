"""Uji `pipeline/orchestrator.py` (Fase 7-8).

Data buatan kecil (pola sinyal sama seperti `test_feature_space.py`) --
DoD Fase 7/8 tidak menuntut skala kohort nyata untuk uji unit; gerbang
`gates/g_random_label.py` dan eksekusi matriks penuh (Fase 8) yang memakai
data nyata."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from pipeline import orchestrator as orch
from pipeline.feature_space import clear_feature_space_cache

N_GENES = 60
CLASSES = ["Luminal A", "Luminal B", "Basal-like", "HER2-enriched"]


def _make_cohort(n_per_class: int, seed: int, duplicate_first_patient: bool = False):
    """Sama seperti `test_feature_space._make_counts_labels`, ditambah
    `patient_barcode` (satu pasien per sampel, kecuali bila
    `duplicate_first_patient` -- dua sampel pertama berbagi satu pasien,
    dipakai menguji StratifiedGroupKFold benar-benar mengelompokkan)."""
    rng = np.random.default_rng(seed)
    n_total = n_per_class * len(CLASSES)
    base_mu = rng.lognormal(mean=3.0, sigma=1.0, size=N_GENES)
    idx = [f"S{i}" for i in range(n_total)]
    labels = [c for c in CLASSES for _ in range(n_per_class)]

    counts = np.zeros((n_total, N_GENES), dtype=int)
    for i, label in enumerate(labels):
        cls_idx = CLASSES.index(label)
        mu = base_mu.copy()
        mu[cls_idx * 5: cls_idx * 5 + 5] *= 16.0
        counts[i] = rng.negative_binomial(n=8, p=8 / (8 + mu))
    counts[:, N_GENES - 1] = rng.integers(50, 500, size=n_total)

    X = pd.DataFrame(counts, index=idx, columns=[f"ENSG{i:011d}" for i in range(N_GENES)])
    y = pd.Series(labels, index=idx, name="pam50_4class")

    patient_ids = [f"PATIENT-{i}" for i in range(n_total)]
    if duplicate_first_patient:
        patient_ids[1] = patient_ids[0]  # sampel S0 dan S1 berbagi satu pasien
    patient_barcode = pd.Series(patient_ids, index=idx, name="patient_barcode")
    return X, y, patient_barcode


@pytest.fixture(autouse=True)
def _clear_caches():
    clear_feature_space_cache()
    orch._PIPELINE_MEMORY.clear(warn=False)
    yield
    clear_feature_space_cache()
    orch._PIPELINE_MEMORY.clear(warn=False)


def test_build_pipeline_rf_has_no_scaler():
    pipe = orch.build_pipeline(tau="raw", smote=False, model_name="rf")
    step_names = [name for name, _ in pipe.steps]
    assert "scaler" not in step_names
    assert step_names == ["features", "model"]


def test_build_pipeline_svm_has_scaler_and_smote():
    pipe = orch.build_pipeline(tau="vst", smote=True, model_name="svm")
    step_names = [name for name, _ in pipe.steps]
    assert step_names == ["features", "scaler", "smote", "model"]


def test_build_param_grid_prefixed_with_model():
    grid = orch.build_param_grid("knn")
    assert set(grid.keys()) == {"model__n_neighbors", "model__weights", "model__metric"}


def test_compute_metrics_keys():
    y_true = np.array(["a", "b", "a", "b"])
    y_pred = np.array(["a", "b", "b", "b"])
    y_proba = np.array([[0.9, 0.1], [0.2, 0.8], [0.4, 0.6], [0.3, 0.7]])
    m = orch.compute_metrics(y_true, y_pred, y_proba, classes=np.array(["a", "b"]))
    assert set(m.keys()) == {
        "f1_macro", "accuracy", "precision_macro", "recall_macro", "roc_auc_ovr_macro",
    }
    assert 0.0 <= m["f1_macro"] <= 1.0


def test_compute_metrics_rejects_corrupt_probability_rows():
    y_true = np.array(["a", "b", "a", "b"])
    y_pred = np.array(["a", "b", "a", "b"])
    probabilities = np.array([[0.9, 0.1], [0.2, 0.8], [0.4, 0.6], [0.3, 0.7]])
    probabilities[0, 1] = np.nan
    with pytest.raises(ValueError, match="Probabilitas"):
        orch.compute_metrics(y_true, y_pred, probabilities, np.array(["a", "b"]))


def test_run_cell_success_and_idempotent(tmp_path):
    X, y, _pb = _make_cohort(n_per_class=15, seed=1)
    X_train, y_train = X.iloc[:48], y.iloc[:48]
    X_test, y_test = X.iloc[48:], y.iloc[48:]

    result = orch.run_cell(
        repeat=0, outer_fold=0, tau="raw", smote=False, model_name="knn",
        X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test,
        results_dir=tmp_path,
    )
    assert result is not None
    assert result.status == "selesai"
    assert result.metrics is not None
    assert "f1_macro" in result.metrics
    assert result.n_train == 48 and result.n_test == 12

    cm_path = tmp_path / result.confusion_matrix_path
    assert cm_path.exists()
    cm = json.loads(cm_path.read_text(encoding="utf-8"))
    assert len(cm["classes"]) == 4
    assert len(cm["matrix"]) == 4

    scores_path = tmp_path / "scores.jsonl"
    assert len(scores_path.read_text(encoding="utf-8").strip().splitlines()) == 1

    # panggilan kedua dengan kunci identik -- dilewati, TIDAK dijalankan ulang
    result2 = orch.run_cell(
        repeat=0, outer_fold=0, tau="raw", smote=False, model_name="knn",
        X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test,
        results_dir=tmp_path,
    )
    assert result2 is None
    assert len(scores_path.read_text(encoding="utf-8").strip().splitlines()) == 1


def test_run_cell_records_failure_not_raise(tmp_path, monkeypatch):
    """PRD §4.7 penanganan galat wajib: sel yang melempar galat (mis.
    `CalibratedClassifierCV`/`SMOTE` gagal pada partisi kecil) ditulis
    sebagai baris JSONL berstatus 'gagal', TIDAK menghentikan proses --
    dipaksakan di sini lewat galat sintetis pada `GridSearchCV.fit` (SMOTE
    imbalanced-learn 0.14.2 ternyata memangkas `k_neighbors` otomatis alih-
    alih gagal pada kelas kecil, jadi kegagalan nyata tidak dapat dipicu
    lewat ukuran data semata -- diverifikasi langsung sebelum menulis uji
    ini)."""
    def _raise(*args, **kwargs):
        raise RuntimeError("galat sintetis untuk menguji penanganan galat")

    monkeypatch.setattr(orch.GridSearchCV, "fit", _raise)

    X, y, _pb = _make_cohort(n_per_class=15, seed=2)
    X_train, y_train = X.iloc[:48], y.iloc[:48]
    X_test, y_test = X.iloc[48:], y.iloc[48:]

    result = orch.run_cell(
        repeat=0, outer_fold=0, tau="raw", smote=True, model_name="knn",
        X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test,
        results_dir=tmp_path,
    )
    assert result is not None
    assert result.status == "gagal"
    assert result.metrics is None
    assert "galat sintetis" in result.error_message

    rows = [json.loads(l) for l in (tmp_path / "scores.jsonl").read_text(encoding="utf-8").strip().splitlines()]
    assert len(rows) == 1
    assert rows[0]["status"] == "gagal"


def test_nonfinite_selected_inner_score_never_counts_as_success(tmp_path, monkeypatch):
    class InvalidSearch:
        def __init__(self, *_args, **_kwargs):
            self.n_splits_ = 3
        def fit(self, _X, _y):
            self.cv_results_ = {
                "params": [{}], "mean_test_score": [float("nan")],
                "split0_test_score": [float("nan")],
                "split1_test_score": [float("nan")],
                "split2_test_score": [float("nan")],
            }
            self.best_index_ = 0
            self.best_params_ = {}
            self.best_score_ = float("nan")
            return self

    monkeypatch.setattr(orch, "GridSearchCV", InvalidSearch)
    X, y, _ = _make_cohort(n_per_class=4, seed=11)
    result = orch.run_cell(
        0, 0, "raw", False, "knn", X.iloc[:12], y.iloc[:12],
        X.iloc[12:], y.iloc[12:], tmp_path,
    )
    assert result.status == "gagal"
    assert "inner CV" in result.error_message


def test_build_outer_folds_respects_patient_grouping():
    X, y, pb = _make_cohort(n_per_class=15, seed=3, duplicate_first_patient=True)
    folds = orch.build_outer_folds(X, y, pb, seed=42)
    assert len(folds) == 5
    for train_idx, test_idx in folds:
        train_patients = set(pb.loc[train_idx])
        test_patients = set(pb.loc[test_idx])
        assert train_patients.isdisjoint(test_patients), (
            "pasien yang sama muncul di latih DAN uji -- StratifiedGroupKFold "
            "gagal mengelompokkan (kebocoran level-pasien)"
        )
        # S0 dan S1 berbagi satu pasien -- keduanya harus selalu di sisi yang sama
        if "S0" in train_idx or "S0" in test_idx:
            same_side = train_idx if "S0" in train_idx else test_idx
            assert "S1" in same_side


def test_run_repeat_folds_json_idempotent_on_resume(tmp_path, monkeypatch):
    """Regresi: memanggil `run_repeat` DUA KALI untuk repeat yang SAMA (mis.
    proses dimulai ulang di tengah eksekusi, R6) sebelumnya menambah baris
    DUPLIKAT ke folds.json -- `_append_folds_json` sekarang idempoten
    seperti `write_cell_result`."""
    X, y, pb = _make_cohort(n_per_class=15, seed=20)

    # Percepat: batasi ke satu sel saja (bukan 32) agar uji ini cepat --
    # tujuannya menguji folds.json, bukan menjalankan ulang seluruh matriks.
    monkeypatch.setattr(orch, "ALL_CELLS", [("raw", False, "knn")])

    orch.run_repeat(0, X, y, pb, results_dir=tmp_path)
    orch.run_repeat(0, X, y, pb, results_dir=tmp_path)  # simulasi dimulai ulang

    folds_data = json.loads((tmp_path / "folds.json").read_text(encoding="utf-8"))
    assert len(folds_data["repeats"]) == 1
    assert folds_data["repeats"][0]["repeat"] == 0


def test_run_repeat_skips_write_genes_diagnostics_for_completed_folds(tmp_path, monkeypatch):
    """Regresi utama untuk dukungan Colab/komputer kampus: melanjutkan
    eksekusi terputus (R6) TIDAK BOLEH membayar ulang `write_genes_diagnostics`
    (16 pemasangan DESeq2 + 4 VstTransform.fit TIDAK ter-cache) untuk lipatan
    luar yang seluruh selnya sudah tercatat DAN berkas genes/*.json sudah
    ada. Sebelum perbaikan ini, fungsi itu dipanggil TANPA PENJAGA sama
    sekali di setiap pemanggilan ulang run_repeat."""
    X, y, pb = _make_cohort(n_per_class=15, seed=21)
    monkeypatch.setattr(orch, "ALL_CELLS", [("raw", False, "knn"), ("median_ratio_log2", False, "rf")])

    # Jalanan PERTAMA: penuh, sungguh-sungguh menjalankan seluruh 5 lipatan
    # x 2 sel serta menuliskan diagnostik gen untuk masing-masing.
    orch.run_repeat(0, X, y, pb, results_dir=tmp_path)

    scores_path = tmp_path / "scores.jsonl"
    n_lines_after_first = len(scores_path.read_text(encoding="utf-8").strip().splitlines())
    assert n_lines_after_first == 5 * 2  # 5 lipatan luar x 2 sel
    assert len(list((tmp_path / "genes").glob("*.json"))) == 5

    # Pasang mata-mata SETELAH jalanan pertama -- pada jalanan KEDUA (simulasi
    # pelanjutan setelah proses terputus), write_genes_diagnostics TIDAK
    # BOLEH terpanggil sama sekali, karena seluruh 5 lipatan sudah lengkap.
    call_count = {"n": 0}

    def spy(*args, **kwargs):
        call_count["n"] += 1
        raise AssertionError(
            "write_genes_diagnostics terpanggil pada lipatan yang sudah "
            "lengkap -- penjaga outer_fold_cells_done gagal mencegahnya"
        )

    monkeypatch.setattr(orch, "write_genes_diagnostics", spy)

    orch.run_repeat(0, X, y, pb, results_dir=tmp_path)  # simulasi dimulai ulang

    assert call_count["n"] == 0
    n_lines_after_second = len(scores_path.read_text(encoding="utf-8").strip().splitlines())
    assert n_lines_after_second == n_lines_after_first  # tidak ada baris baru/duplikat


def test_write_genes_diagnostics_four_entries(tmp_path):
    X, y, _pb = _make_cohort(n_per_class=15, seed=4)
    entries = orch.write_genes_diagnostics(0, 0, X, y, tmp_path)
    assert len(entries) == 4
    names = {e["partisi"] for e in entries}
    assert names == {"inner_0", "inner_1", "inner_2", "outer_full"}
    for e in entries:
        assert "n_gene_de" in e and "n_gene_rfe" in e
        assert len(e["filtered_genes"]) == e["n_gene_filter"]
        assert len(e["selected_de_genes"]) == e["n_gene_de"]
        assert len(e["selected_genes"]) == e["n_gene_rfe"]
        assert "de_dispersion_fit_type" in e["de_diagnostics"]
        # VST is fitted in the actual cell, not redundantly for this report.
        assert "vst_fit_type" not in e
        assert "n_pam50_retained" in e

    out_path = tmp_path / "genes" / "0_0.json"
    assert out_path.exists()
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert len(loaded) == 4

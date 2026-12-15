r"""Orkestrasi eksperimen (PRD §4.7, rencana implementasi Fase 7-8).

Topologi (D6, PRD §4.7):

    untuk setiap pengulangan rho:
        bangkitkan 5 lipatan luar (StratifiedGroupKFold, grup=patient_barcode)
        simpan penetapan lipatan SEBELUM sel pertama dijalankan
        untuk setiap lipatan luar r:
            untuk setiap sel (tau, S, M) dalam 32 sel:
                bila sudah ada: lewati
                Pipe = [FeatureSpaceBuilder(tau), Scaler?, SMOTE?, M]
                cari = GridSearchCV(Pipe, kisi[M], cv=StratifiedKFold(3), f1_macro)
                cari.fit(X_latih_luar, y_latih_luar)
                y_pred, y_proba = pasang_ulang.predict/predict_proba(X_uji_luar)
                tulis satu baris JSONL, TERMASUK saat galat

Cache DUA TINGKAT (D7):
  tingkat-1 (`feature_space._fit_de_and_rfe_cached`, joblib.Memory langsung
    pada fungsi) -- langkah 2-4 (DE+RFE), tidak bergantung tau, dibagi
    keempat tau untuk PARTISI yang sama.
  tingkat-2 (`imblearn.pipeline.Pipeline(memory=...)`) -- men-cache
    fit_transform SETIAP langkah Pipeline (termasuk transformasi tau
    lengkap) keyed oleh (estimator+params, X, y), dibagi ANTAR kandidat
    hiperparameter GridSearchCV dan antar sel (smote/model) yang memakai
    tau+partisi yang SAMA. Tanpa tingkat-2 ini, VST/DE/RFE akan terhitung
    ulang untuk SETIAP kombinasi kandidat-lipatan-dalam GridSearchCV --
    inilah beda antara desain ini dengan draf awal yang gagal gerbang
    cache (lihat 00_kontrak_riset_kode.md dan audit Fase 5 §0)."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import time
import uuid
import warnings
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from pipeline import config
from pipeline.feature_space import FeatureSpaceBuilder, _fit_de_and_rfe_cached
from pipeline.filtering import filter_genes_label_free
from pipeline.models import MODEL_GRIDS, n_iter_of
from pipeline.pam50_genes import map_pam50_genes_to_matrix
from pipeline.schema import (
    CellResult, cell_already_done, confusion_matrix_filename, genes_filename,
    outer_fold_cells_done, write_cell_result,
)
from pipeline.validation import validate_cohort, validate_split
from pipeline.execution import (
    RunLock, cell_state, commit_cell, initialize_run, load_manifest,
    publish_snapshot, rebuild_scores_jsonl, record_session, status_summary,
)
from pipeline.execution.store import validate_genes_diagnostics

logger = logging.getLogger(__name__)

CODE_VERSION = "2.0-train-only-filter"

_PIPELINE_MEMORY = joblib.Memory(
    location=str(config.CACHE_DIR / "sklearn_pipeline"), verbose=0,
)

# 32 sel = 4 tau x 2 smote x 4 model (rancangan beku, D dari kontrak riset §2).
ALL_CELLS = [
    (tau, smote, model)
    for tau in config.TRANSFORM_LEVELS
    for smote in config.SMOTE_LEVELS
    for model in config.MODEL_LEVELS
]
assert len(ALL_CELLS) == 32


# ---------------------------------------------------------------------------
# Muat kohort
# ---------------------------------------------------------------------------
def load_full_cohort() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Load the full raw-count gene universe and validate patient-level input.

    Low-expression filtering is fitted by FeatureSpaceBuilder separately for
    each active training partition, never here on the full cohort.
    """
    counts_path = config.DATA_PROCESSED_DIR / "counts_raw_n800.parquet"
    labels_path = config.DATA_PROCESSED_DIR / "labels_n800.parquet"
    meta_path = config.DATA_PROCESSED_DIR / "sample_meta_final.parquet"
    gene_meta_path = config.DATA_PROCESSED_DIR / "gene_meta_n800.parquet"

    inputs = (counts_path, labels_path, meta_path, gene_meta_path)
    if all(path.exists() for path in inputs):
        counts_full = pd.read_parquet(counts_path)
        labels = pd.read_parquet(labels_path)["pam50_4class"]
        sample_meta = pd.read_parquet(meta_path)
        gene_meta = pd.read_parquet(gene_meta_path)
    else:
        missing = [str(path) for path in inputs if not path.is_file()]
        raise FileNotFoundError(
            "Empat input kohort harus tersedia sebelum preflight; "
            f"input yang hilang: {missing}. Kurasi data dijalankan terpisah, "
            "bukan saat eksperimen supaya run historis tidak berubah."
        )

    if not labels.index.is_unique or set(labels.index) != set(counts_full.index):
        raise ValueError("ID label tidak satu-ke-satu dengan matriks hitungan")
    if "sample_barcode" not in sample_meta or not sample_meta["sample_barcode"].is_unique:
        raise ValueError("Metadata sampel tidak memiliki barcode unik")
    sample_meta = sample_meta.set_index("sample_barcode")
    if set(sample_meta.index) != set(counts_full.index):
        raise ValueError("ID metadata sampel tidak satu-ke-satu dengan matriks hitungan")
    labels = labels.reindex(counts_full.index)
    if not labels.equals(sample_meta["pam50_4class"].reindex(counts_full.index)):
        raise ValueError("Label parquet dan metadata sampel tidak sama")
    patient_barcode = sample_meta["patient_barcode"].reindex(counts_full.index)
    validate_cohort(counts_full, labels, patient_barcode, gene_meta)
    logger.info(
        "Kohort dimuat: %d sampel x %d gen mentah; filter dipasang per train",
        counts_full.shape[0], counts_full.shape[1],
    )
    return counts_full, labels, patient_barcode


# ---------------------------------------------------------------------------
# Konstruksi pipeline
# ---------------------------------------------------------------------------
def build_pipeline(
    tau: str, smote: bool, model_name: str,
    d_select: int = config.RFE_N_FEATURES_TARGET, stage2_mode: str = "rfe",
) -> ImbPipeline:
    """[FeatureSpaceBuilder(tau), Scaler?, SMOTE?, model] -- Scaler untuk
    semua model KECUALI rf (D dari rancangan beku); SMOTE (bila S1) adalah
    langkah TERAKHIR sebelum pengklasifikasi, setelah standardisasi (PRD
    §4.5). `memory=` mengaktifkan cache tingkat-2 (lihat catatan modul).

    `d_select`/`stage2_mode`: diteruskan ke `FeatureSpaceBuilder` -- HANYA
    dipakai analisis pelengkap Fase 8b (§4.4 PRD); eksekusi matriks utama
    (Fase 8) SELALU memakai nilai bawaan (rfe, 200)."""
    steps = [("features", FeatureSpaceBuilder(
        tau=tau, code_version=CODE_VERSION, d_select=d_select, stage2_mode=stage2_mode,
    ))]
    if model_name != "rf":
        steps.append(("scaler", StandardScaler()))
    if smote:
        steps.append((
            "smote",
            SMOTE(k_neighbors=config.SMOTE_K_NEIGHBORS, random_state=config.MASTER_SEED),
        ))
    base_estimator, _ = MODEL_GRIDS[model_name]
    steps.append(("model", clone(base_estimator)))
    return ImbPipeline(steps, memory=_PIPELINE_MEMORY)


def build_param_grid(model_name: str) -> dict:
    _, grid = MODEL_GRIDS[model_name]
    return {f"model__{k}": v for k, v in grid.items()}


# ---------------------------------------------------------------------------
# Metrik
# ---------------------------------------------------------------------------
def compute_metrics(y_true, y_pred, y_proba: np.ndarray, classes: np.ndarray) -> dict[str, float]:
    classes = np.asarray(classes)
    probabilities = np.asarray(y_proba, dtype=float)
    if (classes.ndim != 1 or probabilities.ndim != 2 or
        probabilities.shape != (len(y_true), len(classes)) or
        not np.isfinite(probabilities).all() or
        (probabilities < -1e-8).any() or (probabilities > 1 + 1e-8).any() or
        not np.allclose(probabilities.sum(axis=1), 1.0, rtol=0, atol=1e-6)):
        raise ValueError("Probabilitas prediksi tidak sah atau tidak selaras dengan kelas")
    if not set(y_true).issubset(set(classes)) or not set(y_pred).issubset(set(classes)):
        raise ValueError("Label uji/prediksi di luar kelas model")
    metrics = {
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    try:
        if len(classes) == 2:
            auc = roc_auc_score(y_true, probabilities[:, 1], labels=classes)
        else:
            auc = roc_auc_score(
                y_true, probabilities, multi_class="ovr", average="macro", labels=classes,
            )
        metrics["roc_auc_ovr_macro"] = float(auc)
    except ValueError as exc:
        if set(y_true) == set(classes):
            raise
        logger.warning("roc_auc_ovr_macro tidak terhitung: %s", exc)
        metrics["roc_auc_ovr_macro"] = float("nan")
    return metrics


# ---------------------------------------------------------------------------
# Partisi latih-dalam (dipakai bersama: folds.json, pra-hangat cache tingkat-1,
# dan cv= GridSearchCV -- HARUS StratifiedKFold identik agar splitnya sama
# persis, prasyarat cache tingkat-1/tingkat-2 berbagi partisi yang benar).
# ---------------------------------------------------------------------------
def _inner_cv() -> StratifiedKFold:
    return StratifiedKFold(n_splits=config.N_INNER_FOLDS, shuffle=False)


def compute_inner_partitions(X_train_outer: pd.DataFrame, y_train_outer: pd.Series) -> list[tuple[str, pd.DataFrame, pd.Series]]:
    partitions = []
    for i, (train_idx, _val_idx) in enumerate(_inner_cv().split(X_train_outer, y_train_outer)):
        partitions.append((
            f"inner_{i}", X_train_outer.iloc[train_idx], y_train_outer.iloc[train_idx],
        ))
    return partitions


def write_genes_diagnostics(
    repeat: int, outer_fold: int, X_train_outer: pd.DataFrame, y_train_outer: pd.Series,
    results_dir: Path,
) -> list[dict]:
    """Record train-only filter/DE/RFE gene IDs and prewarm their shared cache.

    VST is not fitted just for this diagnostic; its effective fit type is
    captured from the fitted model used by the cell.
    """
    partitions = compute_inner_partitions(X_train_outer, y_train_outer)
    partitions.append(("outer_full", X_train_outer, y_train_outer))

    entries = []
    diagnostics_run_id = (load_manifest(results_dir)["run_id"]
                          if (results_dir / "run_manifest.json").is_file() else None)
    for name, X_part, y_part in partitions:
        filtered = filter_genes_label_free(X_part, gene_meta=None, restrict_protein_coding=False)
        if len(filtered) == 0:
            raise ValueError(f"Partisi {name}: filter ekspresi rendah tidak menyisakan gen")
        X_filtered = X_part.loc[:, filtered]
        g_de, g_200, diagnostics = _fit_de_and_rfe_cached(X_filtered, y_part, CODE_VERSION)
        pam50_map = map_pam50_genes_to_matrix(filtered)
        n_pam50_retained = len(set(pam50_map.values()) & set(g_200))
        gene_hash = hashlib.sha256("\n".join(map(str, g_200)).encode("utf-8")).hexdigest()

        entries.append({
            "partisi": name,
            "run_id": diagnostics_run_id,
            "train_sample_ids": [str(sample_id) for sample_id in X_part.index],
            "n_gene_input": X_part.shape[1],
            "n_gene_filter": len(filtered),
            "filtered_genes": [str(g) for g in filtered],
            "selected_de_genes": [str(g) for g in g_de],
            "selected_genes": [str(g) for g in g_200],
            "selected_genes_sha256": gene_hash,
            "n_gene_de": len(g_de),
            "n_gene_rfe": len(g_200),
            "n_pam50_retained": n_pam50_retained,
            "de_diagnostics": diagnostics,
        })

    genes_dir = results_dir / "genes"
    genes_dir.mkdir(parents=True, exist_ok=True)
    out_path = genes_dir / genes_filename(repeat, outer_fold)
    if out_path.exists():
        raise FileExistsError(f"Diagnostik gen sudah ada; jangan timpa: {out_path}")
    temporary = out_path.with_name(out_path.name + f".{uuid.uuid4().hex}.incomplete")
    with temporary.open("x", encoding="utf-8") as f:
        json.dump(entries, f, indent=2, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, out_path)
    logger.info("Diagnostik gen ditulis: %s", out_path)
    return entries


# ---------------------------------------------------------------------------
# Satu sel
# ---------------------------------------------------------------------------
def run_cell(
    repeat: int, outer_fold: int, tau: str, smote: bool, model_name: str,
    X_train: pd.DataFrame, y_train: pd.Series, X_test: pd.DataFrame, y_test: pd.Series,
    results_dir: Path,
    d_select: int = config.RFE_N_FEATURES_TARGET, stage2_mode: str = "rfe",
    test_patients: pd.Series | None = None,
) -> CellResult | None:
    """Satu sel matriks. Mengembalikan None bila attempt sukses terverifikasi
    sudah ada pada run terkelola. Jalur legacy membaca scores.jsonl hanya
    untuk uji/skrip lama. `d_select`/`stage2_mode`: HANYA untuk analisis pelengkap
    Fase 8b (`pipeline/supplementary/`), diteruskan apa adanya ke
    `build_pipeline`/`FeatureSpaceBuilder`."""
    key = (repeat, outer_fold, tau, smote, model_name)
    managed = (results_dir / "run_manifest.json").is_file()
    if managed and (test_patients is None or
                    not test_patients.index.equals(X_test.index) or test_patients.isna().any()):
        raise ValueError("Run terkelola memerlukan barcode pasien uji selaras dengan X_test")
    already_succeeded = (
        cell_state(key, results_dir) == "succeeded" if managed
        else cell_already_done(key, results_dir)
    )
    if already_succeeded:
        logger.info("Sel %s sudah tercatat, dilewati", key)
        return None

    pipe = build_pipeline(tau, smote, model_name, d_select=d_select, stage2_mode=stage2_mode)
    grid = build_param_grid(model_name)
    search = GridSearchCV(
        pipe, grid, cv=_inner_cv(), scoring=config.PRIMARY_METRIC,
        n_jobs=config.SKLEARN_N_JOBS, refit=False,
    )

    t0 = time.perf_counter()
    artifacts = {}
    search_seconds = refit_seconds = predict_seconds = None
    quality_flags = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            search.fit(X_train, y_train)
        search_seconds = time.perf_counter() - t0
        search_warnings = [
            {"category": w.category.__name__, "message": str(w.message)}
            for w in caught
        ]
        cv_results = search.cv_results_
        candidate_rows = []
        for i, params in enumerate(cv_results["params"]):
            candidate_rows.append({
                "candidate_index": i,
                "params": params,
                "mean_test_score": float(cv_results["mean_test_score"][i]),
                "split_test_scores": [
                    float(cv_results[f"split{j}_test_score"][i])
                    for j in range(search.n_splits_)
                ],
            })
        if any(not np.isfinite(row["mean_test_score"]) or
               any(not np.isfinite(v) for v in row["split_test_scores"])
               for row in candidate_rows):
            quality_flags.append("nonfinite_inner_candidate_score")
        if any(w["category"] == "FitFailedWarning" for w in search_warnings):
            quality_flags.append("candidate_fit_warning")
        artifacts["search_diagnostics.json"] = {
            "best_index": int(search.best_index_),
            "best_params": search.best_params_,
            "best_score": float(search.best_score_),
            "candidate_results": candidate_rows,
            "warnings": search_warnings,
        }
        selected_candidate = candidate_rows[int(search.best_index_)]
        if (not np.isfinite(float(search.best_score_)) or
            not np.isfinite(selected_candidate["mean_test_score"]) or
            any(not np.isfinite(value) for value in selected_candidate["split_test_scores"])):
            raise ValueError("Skor kandidat terpilih tidak finite pada inner CV")

        refit_start = time.perf_counter()
        best_pipe = clone(pipe).set_params(**search.best_params_)
        with warnings.catch_warnings(record=True) as refit_caught:
            warnings.simplefilter("always")
            best_pipe.fit(X_train, y_train)
        refit_seconds = time.perf_counter() - refit_start
        refit_warnings = [
            {"category": w.category.__name__, "message": str(w.message)}
            for w in refit_caught
        ]
        converged = not any(w["category"] == "ConvergenceWarning" for w in refit_warnings)
        if not converged:
            quality_flags.append("selected_refit_convergence_warning")
        feature_step = best_pipe.named_steps["features"]
        gene_ids = {
            "filtered_genes": [str(g) for g in feature_step.filtered_genes_],
            "selected_de_genes": [str(g) for g in feature_step.selected_de_genes_],
            "selected_genes": [str(g) for g in feature_step.selected_genes_],
            "diagnostics": feature_step.diagnostics_,
        }
        artifacts["genes.json"] = gene_ids
        artifacts["refit_diagnostics.json"] = {
            "warnings": refit_warnings,
            "n_iter": n_iter_of(best_pipe.named_steps["model"]),
            "converged": converged,
        }
        predict_start = time.perf_counter()
        y_pred = best_pipe.predict(X_test)
        y_proba = best_pipe.predict_proba(X_test)
        classes = best_pipe.classes_  # imblearn.Pipeline mendelegasikan ke langkah terakhir
        predict_seconds = time.perf_counter() - predict_start
        fit_seconds = time.perf_counter() - t0

        metrics = compute_metrics(y_test, y_pred, y_proba, classes)
        cm = confusion_matrix(y_test, y_pred, labels=classes)
        cm_payload = {"classes": [str(c) for c in classes], "matrix": cm.tolist()}
        prediction_rows = [
            {
                "sample_id": str(sample_id),
                "patient_barcode": (str(test_patients.loc[sample_id])
                                    if test_patients is not None else None),
                "y_true": str(truth),
                "y_pred": str(prediction),
                "probabilities": {
                    str(class_name): float(probability)
                    for class_name, probability in zip(classes, probabilities)
                },
            }
            for sample_id, truth, prediction, probabilities in zip(
                X_test.index, y_test, y_pred, y_proba
            )
        ]
        artifacts["predictions.json"] = {"classes": [str(c) for c in classes], "rows": prediction_rows}
        artifacts["confusion.json"] = cm_payload
        cm_filename = confusion_matrix_filename(repeat, outer_fold, tau, smote, model_name)
        cm_path = results_dir / "confusion" / cm_filename
        if not managed:
            cm_path.parent.mkdir(parents=True, exist_ok=True)
            with open(cm_path, "w", encoding="utf-8") as f:
                json.dump(cm_payload, f, indent=2, ensure_ascii=False)

        n_iter = n_iter_of(best_pipe.named_steps["model"])

        result = CellResult(
            repeat=repeat, outer_fold=outer_fold, tau=tau, smote=smote, model=model_name,
            status="selesai", metrics=metrics, error_message=None,
            best_params=search.best_params_,
            confusion_matrix_path=(None if managed else
                                   str(cm_path.relative_to(results_dir)).replace("\\", "/")),
            n_train=len(X_train), n_test=len(X_test), fit_seconds=fit_seconds,
            converged=converged, n_iter=n_iter,
        )
    except Exception as exc:  # noqa: BLE001 -- kontrak §4.7: galat sel TIDAK menghentikan proses
        fit_seconds = time.perf_counter() - t0
        logger.exception("Sel %s gagal", key)
        result = CellResult(
            repeat=repeat, outer_fold=outer_fold, tau=tau, smote=smote, model=model_name,
            status="gagal", metrics=None, error_message=f"{type(exc).__name__}: {exc}",
            best_params=None, confusion_matrix_path=None,
            n_train=len(X_train), n_test=len(X_test), fit_seconds=fit_seconds,
            converged=None, n_iter=None,
        )

    if managed:
        committed = {
            **asdict(result), "search_seconds": search_seconds,
            "refit_seconds": refit_seconds, "predict_seconds": predict_seconds,
            "quality_flags": quality_flags,
        }
        commit_cell(results_dir, committed, artifacts)
        # scores.jsonl is a derived report, rebuilt at session boundaries.
        # Rebuilding after every cell would rehash every earlier attempt.
        snapshot_root = os.environ.get("SKRIPSI_SNAPSHOT_ROOT")
        if snapshot_root:
            try:
                publish_snapshot(results_dir, Path(snapshot_root))
            except Exception as exc:
                logger.exception("Checkpoint Drive gagal setelah commit lokal; run dihentikan")
                raise RuntimeError(
                    "Checkpoint gagal; sel lokal sudah tercatat, tetapi belum aman "
                    "untuk melanjutkan sel berikutnya. Pulihkan Drive lalu lanjutkan run."
                ) from exc
    else:
        write_cell_result(result, results_dir)
    return result


# ---------------------------------------------------------------------------
# Lipatan dan pengulangan
# ---------------------------------------------------------------------------
def build_outer_folds(
    counts: pd.DataFrame, labels: pd.Series, patient_barcode: pd.Series, seed: int,
) -> list[tuple[pd.Index, pd.Index]]:
    outer_cv = StratifiedGroupKFold(n_splits=config.N_OUTER_FOLDS, shuffle=True, random_state=seed)
    folds = []
    for train_idx, test_idx in outer_cv.split(counts, labels, groups=patient_barcode):
        train_ids, test_ids = counts.index[train_idx], counts.index[test_idx]
        validate_split(train_ids, test_ids, labels, patient_barcode)
        folds.append((train_ids, test_ids))
    return folds


def _append_folds_json(entry: dict, results_dir: Path) -> None:
    """Idempoten seperti `write_cell_result` (R6): bila `entry["repeat"]`
    sudah tercatat (mis. proses dimulai ulang di tengah satu pengulangan),
    TIDAK menambah duplikat -- penetapan lipatan deterministik terhadap
    seed yang sama, jadi entri baru akan identik, bukan koreksi."""
    path = results_dir / "folds.json"
    data = {"repeats": []}
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    for recorded in data["repeats"]:
        if recorded["repeat"] == entry["repeat"]:
            if recorded != entry:
                raise ValueError(f"Split repeat={entry['repeat']} berbeda dari folds.json yang tersimpan")
            logger.info("folds.json sudah memuat repeat=%d dengan pembagian identik", entry["repeat"])
            return
    data["repeats"].append(entry)
    temporary = path.with_suffix(".json.tmp")
    with open(temporary, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(temporary, path)


def run_repeat(
    repeat: int, counts: pd.DataFrame, labels: pd.Series, patient_barcode: pd.Series,
    results_dir: Path, cells: list[tuple[str, bool, str]] | None = None,
) -> None:
    if cells is None:
        cells = ALL_CELLS
    managed = (results_dir / "run_manifest.json").is_file()
    run_manifest = load_manifest(results_dir) if managed else None
    split_entry = (next(entry for entry in run_manifest["splits"]
                        if entry["repeat"] == repeat) if managed else None)

    seed = config.repeat_seed(repeat)
    outer_folds = build_outer_folds(counts, labels, patient_barcode, seed)

    # Catat penetapan SELURUH lipatan (luar + dalam) SEBELUM sel pertama
    # pengulangan ini dijalankan (D6 topologi).
    repeat_fold_entry = {"repeat": repeat, "seed": seed, "outer_folds": []}
    for outer_fold, (train_idx, test_idx) in enumerate(outer_folds):
        X_train_outer = counts.loc[train_idx]
        y_train_outer = labels.loc[train_idx]
        inner_partitions = compute_inner_partitions(X_train_outer, y_train_outer)
        repeat_fold_entry["outer_folds"].append({
            "outer_fold": outer_fold,
            "train_patient_barcodes": sorted(patient_barcode.loc[train_idx].unique().tolist()),
            "test_patient_barcodes": sorted(patient_barcode.loc[test_idx].unique().tolist()),
            "n_train": len(train_idx), "n_test": len(test_idx),
            "inner_folds": [
                {"inner_fold": i, "train_patient_barcodes":
                    sorted(patient_barcode.loc[X_inner.index].unique().tolist())}
                for i, (_name, X_inner, _y_inner) in enumerate(inner_partitions)
            ],
        })
    _append_folds_json(repeat_fold_entry, results_dir)
    logger.info("Penetapan lipatan pengulangan %d dicatat (%d lipatan luar)", repeat, len(outer_folds))

    for outer_fold, (train_idx, test_idx) in enumerate(outer_folds):
        # Lipatan sudah selesai TOTAL (seluruh sel `cells` tercatat DAN
        # diagnostik gen sudah ada) -- lewati diagnostik dan loop sel sama
        # sekali. Tanpa penjaga ini, melanjutkan eksekusi terputus (R6)
        # membayar ulang empat diagnostik partisi dan lookup cache DE/RFE
        # untuk lipatan yang sudah tuntas setelah sesi Colab terputus.
        genes_path = results_dir / "genes" / genes_filename(repeat, outer_fold)
        genes_valid = genes_path.is_file()
        if managed and genes_valid:
            contract_fold = next(
                entry for entry in split_entry["outer"] if entry["fold"] == outer_fold
            )
            expected_partitions = {"outer_full": contract_fold["train_sample_ids"]}
            expected_partitions.update({
                f"inner_{inner['fold']}": inner["train_sample_ids"]
                for inner in contract_fold["inner"]
            })
            try:
                validate_genes_diagnostics(
                    genes_path, expected_partitions, run_id=run_manifest["run_id"],
                )
            except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
                archive_dir = results_dir / "genes_invalid"
                archive_dir.mkdir(parents=True, exist_ok=True)
                archived = archive_dir / f"{genes_path.stem}_{uuid.uuid4().hex}.json"
                os.replace(genes_path, archived)
                logger.warning(
                    "Diagnostik gen tidak sah dipindah ke %s; akan dihitung ulang: %s",
                    archived, exc,
                )
                genes_valid = False
        fold_complete = (
            all(cell_state((repeat, outer_fold, tau, smote, model), results_dir,
                           run_manifest["run_id"]) == "succeeded"
                for tau, smote, model in cells)
            if managed else outer_fold_cells_done(repeat, outer_fold, cells, results_dir)
        )
        if genes_valid and fold_complete:
            logger.info(
                "Lipatan luar %d (repeat=%d) sudah lengkap (%d sel + diagnostik gen) -- dilewati",
                outer_fold, repeat, len(cells),
            )
            continue

        X_train_outer = counts.loc[train_idx]
        y_train_outer = labels.loc[train_idx]
        X_test_outer = counts.loc[test_idx]
        y_test_outer = labels.loc[test_idx]

        try:
            if not genes_valid:
                write_genes_diagnostics(repeat, outer_fold, X_train_outer, y_train_outer, results_dir)
        except Exception as exc:
            failure_path = results_dir / "fold_failures.jsonl"
            with failure_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({
                    "repeat": repeat, "outer_fold": outer_fold, "stage": "gene_diagnostics",
                    "error": f"{type(exc).__name__}: {exc}",
                }, ensure_ascii=False) + "\n")
            raise

        for tau, smote, model_name in cells:
            logger.info(
                "Menjalankan sel: repeat=%d outer_fold=%d tau=%s smote=%s model=%s",
                repeat, outer_fold, tau, smote, model_name,
            )
            run_cell(
                repeat, outer_fold, tau, smote, model_name,
                X_train_outer, y_train_outer, X_test_outer, y_test_outer, results_dir,
                test_patients=patient_barcode.loc[test_idx],
            )


def _split_contract(
    counts: pd.DataFrame, labels: pd.Series, patient_barcode: pd.Series,
    n_repeats: int,
) -> list[dict]:
    """Freeze the exact sample membership of every outer and inner split."""
    assignments: list[dict] = []
    for repeat in range(n_repeats):
        outer = []
        for fold, (train_ids, test_ids) in enumerate(build_outer_folds(
            counts, labels, patient_barcode, config.repeat_seed(repeat),
        )):
            X_train = counts.loc[train_ids]
            y_train = labels.loc[train_ids]
            inner = []
            for inner_fold, (inner_train, inner_val) in enumerate(_inner_cv().split(X_train, y_train)):
                inner.append({
                    "fold": inner_fold,
                    "train_sample_ids": [str(x) for x in X_train.index[inner_train]],
                    "validation_sample_ids": [str(x) for x in X_train.index[inner_val]],
                })
            outer.append({
                "fold": fold,
                "train_sample_ids": [str(x) for x in train_ids],
                "test_sample_ids": [str(x) for x in test_ids],
                "inner": inner,
            })
        assignments.append({"repeat": repeat, "seed": config.repeat_seed(repeat), "outer": outer})
    return assignments


def _method_contract() -> dict:
    """Record scientific settings as well as source-file hashes."""
    return {
        "n_outer_folds": config.N_OUTER_FOLDS,
        "n_inner_folds": config.N_INNER_FOLDS,
        "master_seed": config.MASTER_SEED,
        "transform_levels": config.TRANSFORM_LEVELS,
        "smote_levels": config.SMOTE_LEVELS,
        "model_levels": config.MODEL_LEVELS,
        "require_genes_diagnostics": True,
        "mapped_reads_threshold": config.MAPPED_READS_THRESHOLD,
        "gene_filter_min_count": config.GENE_FILTER_MIN_COUNT,
        "gene_filter_min_sample_frac": config.GENE_FILTER_MIN_SAMPLE_FRAC,
        "restrict_protein_coding": config.GENE_FILTER_RESTRICT_PROTEIN_CODING,
        "de_alpha": config.DE_ALPHA,
        "de_lfc_threshold": config.DE_LFC_THRESHOLD,
        "de_formal_lfc_test": config.DE_USE_FORMAL_LFC_TEST,
        "rfe_n_features": config.RFE_N_FEATURES_TARGET,
        "rfe_step": config.RFE_STEP,
        "rfe_n_estimators": config.RFE_N_ESTIMATORS,
        "smote_k_neighbors": config.SMOTE_K_NEIGHBORS,
        "mlp_fixed_params": config.MLP_FIXED_PARAMS,
        "svm_calibration_cv": config.SVM_CALIBRATION_CV,
        "svm_calibration_ensemble": config.SVM_CALIBRATION_ENSEMBLE,
        "model_grids": {name: grid for name, (_model, grid) in MODEL_GRIDS.items()},
        "primary_metric": config.PRIMARY_METRIC,
        "code_version": CODE_VERSION,
    }


def _input_paths() -> dict[str, Path]:
    return {
        "counts": config.DATA_PROCESSED_DIR / "counts_raw_n800.parquet",
        "labels": config.DATA_PROCESSED_DIR / "labels_n800.parquet",
        "sample_meta": config.DATA_PROCESSED_DIR / "sample_meta_final.parquet",
        "gene_meta": config.DATA_PROCESSED_DIR / "gene_meta_n800.parquet",
    }


def _check_gate_approval(run_dir: Path, run_id: str) -> None:
    path = run_dir / "gate_report.json"
    if not path.is_file():
        raise RuntimeError(f"Gerbang validasi belum dijalankan untuk run {run_id}: {path}")
    report = json.loads(path.read_text(encoding="utf-8"))
    summary = report.get("ringkasan", {})
    session = report.get("gate_session_id")
    if (report.get("run_fingerprint") != run_id or
        summary.get("run_fingerprint") != run_id or
        summary.get("gate_session_id") != session or
        not summary.get("fase_8_diizinkan") or
        not summary.get("semua_gerbang_keras_lulus")):
        raise RuntimeError(f"Bukti gerbang tidak sah atau gagal untuk run {run_id}")
    required = ("G-smoke", "G-transform", "G-label-acak", "G-cache-versi",
                "G-cache-jumlah-DE", "G-cache-jumlah-partisi", "G-benchmark")
    for name in required:
        gate = report.get("gates", {}).get(name, {})
        if (not gate.get("lulus") or gate.get("run_fingerprint") != run_id or
            gate.get("gate_session_id") != session):
            raise RuntimeError(f"Gerbang {name} tidak lulus untuk run {run_id}")


def main(n_repeats: int | None = None, results_dir: Path | None = None, *,
         preflight: bool = False) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if n_repeats is None:
        n_repeats = config.N_REPEATS_TARGET
    if n_repeats < 1:
        raise ValueError("n_repeats harus positif")
    results_root = Path(results_dir) if results_dir is not None else config.RESULTS_DIR
    counts, labels, patient_barcode = load_full_cohort()
    run = initialize_run(
        results_root, n_repeats=n_repeats, input_paths=_input_paths(),
        split_payload=_split_contract(counts, labels, patient_barcode, n_repeats),
        config_payload=_method_contract(),
    )
    info = {"run_id": run.run_id, "run_dir": str(run.path.resolve())}
    if preflight:
        return info
    _check_gate_approval(run.path, run.run_id)
    with RunLock(run.path):
        snapshot_root = os.environ.get("SKRIPSI_SNAPSHOT_ROOT")
        record_session(run.path, {
            "pydeseq2_n_cpus": config.PYDESEQ2_N_CPUS,
            "sklearn_n_jobs": config.SKLEARN_N_JOBS,
            "cache_dir": str(config.CACHE_DIR.resolve()),
            "results_root": str(results_root.resolve()),
            "snapshot_root": os.environ.get("SKRIPSI_SNAPSHOT_ROOT"),
            "runtime": platform.platform(),
        })
        rebuild_scores_jsonl(run.path)
        if snapshot_root:
            # A previous process may have committed a cell locally just before
            # Drive failed. Catch it up before paying for another fit.
            publish_snapshot(run.path, Path(snapshot_root))
        for repeat in range(n_repeats):
            logger.info("=== Pengulangan %d/%d; run %s ===", repeat + 1, n_repeats, run.run_id)
            run_repeat(repeat, counts, labels, patient_barcode, run.path)
        rebuild_scores_jsonl(run.path)
        status = status_summary(run_dir=run.path)
        if not status["local_complete"]:
            raise RuntimeError(f"Run belum lengkap: {status}")
        if snapshot_root:
            publish_snapshot(run.path, Path(snapshot_root))
        logger.info("Seluruh %d sel run %s selesai: %s", status["expected"], run.run_id, run.path)
    return {**info, **status}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Jalankan eksperimen dengan identitas run terisolasi")
    parser.add_argument("--n-repeats", type=int, default=None)
    parser.add_argument("--results-dir", type=Path, default=None, help="root berisi runs/<run_id>")
    parser.add_argument("--preflight", action="store_true", help="validasi dan tetapkan ID tanpa fitting")
    args = parser.parse_args()
    print(json.dumps(main(n_repeats=args.n_repeats, results_dir=args.results_dir,
                          preflight=args.preflight), ensure_ascii=False))

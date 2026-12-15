"""Gerbang G-RF (PRD §6, lunak -- mencatat, tidak memblokir Fase 8).

Urutan verifikasi H8 (`01_temuan_riset_kode.md`, dikoreksi audit Fase 5
T-02/T-03): SEBELUM menyalahkan presisi float32 untuk kegagalan kesetaraan
RF(T1)=RF(T3), periksa R16 lebih dahulu -- apakah faktor ukuran VST
(`dds.obs["size_factors"]`) SAMA dengan faktor ukuran median-of-ratios T3
(`deseq2_norm_fit`). Bila faktor ukuran berbeda, ketidaksetaraan RF BUKAN
bug, melainkan konsekuensi logis (T1 dan T3 tidak lagi monoton satu sama
lain bila besaran dasarnya berbeda).

Dijalankan pada data NYATA (satu partisi latih kohort proyek), bukan
sintetis -- kontras dengan draf riset lama yang memakai proksi dan gagal
memasang RF sesungguhnya (T-02).
"""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from pipeline.config import DATA_PROCESSED_DIR, RESULTS_DIR
from pipeline.feature_space import FeatureSpaceBuilder
from pipeline.gates._common import atomic_json, isolated_gate_cache

logger = logging.getLogger(__name__)


def run_g_rf_equivalence(counts: pd.DataFrame, labels: pd.Series) -> dict:
    """Jalankan urutan verifikasi H8 lengkap pada satu partisi nyata.

    Mengembalikan dict siap-serialisasi untuk gate_report.json, memuat
    hasil langkah (a) perbandingan faktor ukuran dan, bila sama, hasil
    langkah (b) perbandingan RF sesungguhnya pada 200 gen."""
    result: dict = {"gate": "G-RF", "sifat": "lunak"}

    # --- Langkah (a): bangun FeatureSpaceBuilder untuk T1 dan T3 pada
    # PARTISI LATIH YANG SAMA, ambil faktor ukuran masing-masing. ---
    fsb_t1 = FeatureSpaceBuilder(tau="vst").fit(counts, labels)
    fsb_t3 = FeatureSpaceBuilder(tau="median_ratio_log2").fit(counts, labels)

    # T1: faktor ukuran VST tersimpan di dds_.obs["size_factors"] setelah
    # fit_size_factors(); dds_ adalah atribut VstTransform.
    vst_size_factors = fsb_t1.tau_transform_.dds_.obs["size_factors"]
    # T3: faktor ukuran median-of-ratios -- HARUS ditaksir ulang dengan
    # rumus yang sama seperti deseq2_norm_transform, sebab
    # MedianRatioLog2Transform tidak menyimpan size_factors_ langsung
    # (hanya logmeans_/filtered_genes_). Hitung eksplisit di sini agar
    # perbandingannya jujur terhadap definisi PyDESeq2 sesungguhnya.
    t3 = fsb_t3.tau_transform_
    with np.errstate(divide="ignore"):
        log_counts = np.log(counts.values)
    filtered_mask = t3.filtered_genes_.values
    log_ratios = log_counts[:, filtered_mask] - t3.logmeans_.values[filtered_mask]
    t3_size_factors = np.exp(np.median(log_ratios, axis=1))
    t3_size_factors = pd.Series(t3_size_factors, index=counts.index)

    diff = (vst_size_factors - t3_size_factors).abs()
    max_rel_diff = float((diff / t3_size_factors.abs()).max())
    size_factors_match = bool(np.allclose(
        vst_size_factors.values, t3_size_factors.values, rtol=1e-3,
    ))

    result["size_factors_identik"] = size_factors_match
    result["size_factors_max_selisih_relatif"] = max_rel_diff
    result["vst_size_factors_sample"] = vst_size_factors.head(3).to_dict()
    result["t3_size_factors_sample"] = t3_size_factors.head(3).to_dict()

    if not size_factors_match:
        result["kesimpulan"] = (
            "Faktor ukuran VST dan T3 BERBEDA (R16 terkonfirmasi). "
            "Ketidaksetaraan RF(T1)!=RF(T3), bila teramati, BUKAN bug "
            "implementasi -- ini konsekuensi logis karena T1 dan T3 tidak "
            "lagi monoton satu sama lain. D8: revisi Bab 2 §2.4.4/§2.5.3 "
            "diperlukan (klaim kesetaraan tidak dapat dipertahankan tanpa "
            "kualifikasi tambahan)."
        )
        result["rf_predict_dibandingkan"] = False
        return result

    # --- Langkah (b): faktor ukuran sama -> pasang RF sesungguhnya pada
    # 200 gen partisi ini untuk T1 dan T3, bandingkan predict/importances. ---
    x_t1 = fsb_t1.transform(counts)
    x_t3 = fsb_t3.transform(counts)
    # kolom (gen) harus identik karena penguncian gen -- verifikasi eksplisit
    assert list(x_t1.columns) == list(x_t3.columns), (
        "Himpunan gen T1 dan T3 berbeda -- penguncian gen gagal, "
        "perbandingan RF tidak bermakna."
    )

    rf_t1 = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=1)
    rf_t3 = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=1)
    rf_t1.fit(x_t1.values, labels.values)
    rf_t3.fit(x_t3.values, labels.values)

    pred_t1 = rf_t1.predict(x_t1.values)
    pred_t3 = rf_t3.predict(x_t3.values)
    predictions_identical = bool(np.array_equal(pred_t1, pred_t3))

    imp_t1 = rf_t1.feature_importances_
    imp_t3 = rf_t3.feature_importances_
    importances_identical = bool(np.array_equal(imp_t1, imp_t3))
    max_importance_diff = float(np.abs(imp_t1 - imp_t3).max())

    result["rf_predict_dibandingkan"] = True
    result["predictions_identik"] = predictions_identical
    result["importances_identik"] = importances_identical
    result["importances_max_selisih"] = max_importance_diff
    result["kesimpulan"] = (
        "Kesetaraan RF(T1)=RF(T3) TERVERIFIKASI pada partisi nyata ini."
        if predictions_identical and importances_identical else
        "Faktor ukuran identik TETAPI RF(T1) != RF(T3) -- kemungkinan "
        "presisi float32 (C3 01_temuan_riset_kode.md). D8: tetapkan "
        "toleransi eksplisit (bukan klaim identik mutlak), lihat selisih "
        f"importances maksimum = {max_importance_diff:.2e}."
    )
    return result


def main() -> int:
    logging.basicConfig(level=logging.INFO)
    counts_path = DATA_PROCESSED_DIR / "counts_raw_n800.parquet"
    labels_path = DATA_PROCESSED_DIR / "labels_n800.parquet"
    if not counts_path.exists():
        print(
            f"[G-RF] {counts_path} belum ada -- jalankan "
            f"pipeline/tests/test_filtering.py lebih dahulu untuk "
            f"membangun cache matriks kohort 800.", file=sys.stderr,
        )
        return 2

    from pipeline.orchestrator import load_full_cohort
    counts_full, labels_full, _patients = load_full_cohort()

    # Gunakan gen yang sudah lolos filter bebas label (Fase 2), dan SATU
    # partisi latih nyata (80% acak, seed tetap) sebagai "partisi latih"
    # untuk gerbang ini -- bukan seluruh kohort (mensimulasikan skala
    # partisi latih dalam sesungguhnya).
    from pipeline.filtering import filter_genes_label_free
    rng = np.random.default_rng(42)
    idx = rng.choice(counts_full.shape[0], size=int(counts_full.shape[0] * 0.8), replace=False)
    counts_partition = counts_full.iloc[idx]
    kept_genes = filter_genes_label_free(counts_partition)
    counts_partition = counts_partition.loc[:, kept_genes]
    labels_partition = labels_full.iloc[idx]

    print(f"[G-RF] Partisi latih: {counts_partition.shape[0]} sampel x "
          f"{counts_partition.shape[1]} gen")

    with isolated_gate_cache(RESULTS_DIR):
        result = run_g_rf_equivalence(counts_partition, labels_partition)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "gate_g_rf_equivalence.json"
    atomic_json(out_path, result)

    # Digabung ke results/gate_report.json bersama (Fase 7 §0: satu nama
    # tunggal) -- mekanisme _common.record_gate_result belum ada saat
    # skrip ini pertama ditulis (Fase 4), disatukan di sini agar
    # run_all.py melihat G-RF juga.
    from pipeline.gates._common import record_gate_result
    record_gate_result(
        "G-RF", bool(result.get("kesimpulan", "").startswith("Kesetaraan")),
        "lunak", result, RESULTS_DIR,
    )

    print(f"[G-RF] {result['kesimpulan']}")
    print(f"[G-RF] Hasil tersimpan: {out_path}")
    return 0  # gerbang LUNAK -- selalu keluar 0, hasil dicatat bukan diblokir


if __name__ == "__main__":
    raise SystemExit(main())

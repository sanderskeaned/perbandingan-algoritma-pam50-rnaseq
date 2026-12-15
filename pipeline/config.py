"""Satu sumber kebenaran untuk seluruh konstanta rancangan beku.

Setiap angka di sini merujuk `design/03_PRD.md` §3 (tabel keputusan D1-D15)
dan `proposal/latex/sections/03_bab3_metodologi.tex`. Tidak ada modul lain
yang menuliskan ulang angka-angka ini secara tertanam (hardcoded) -- bila
sebuah nilai perlu dipakai di tempat lain, impor dari sini.

Nilai target R=3 dan ambang QC tercatat di sini; benchmark mengukur
kelayakan tanpa mengubah protokol secara otomatis. Parameter mesin dan
lingkungan sesi disimpan pada direktori run yang terisolasi.
"""
from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Jalur proyek
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = Path(os.environ.get("SKRIPSI_RESULTS_DIR", PROJECT_ROOT / "results"))
# Set both paths before importing pipeline modules. The Colab runner uses a
# separate local cache for every protocol run and keeps historical R=1 intact.
CACHE_DIR = Path(os.environ.get("SKRIPSI_CACHE_DIR", PROJECT_ROOT / ".cache" / "joblib"))

# ---------------------------------------------------------------------------
# D1 -- Kurasi kohort (PRD §3, §4.1; H1; deduplikasi dikoreksi B-05 --
# aturan naskah literal: tumor primer -> label sahih -> alur GDC termutakhir
# -> bacaan terpetakan tertinggi. TIDAK ADA preferensi vial atau ukuran
# pustaka total -- itu bukan aturan naskah.)
# ---------------------------------------------------------------------------
SAMPLE_TYPE_PRIMARY_TUMOR = "01"  # kode jenis sampel barcode TCGA
EXPECTED_COHORT_SIZE_AFTER_DEDUP = 819  # sebelum ambang mutu D3

# D3 -- ambang mutu sampel, DITETAPKAN DI MUKA (dikoreksi B-04: bukan hasil
# pencarian/pemilihan berdasarkan dampak kelas -- itu melanggar disiplin
# "ambang ditetapkan di muka" yang naskah sendiri tuntut, 02_bab2 baris 197).
# 0,80 = konvensi umum kendali mutu proporsi bacaan terpeta pada penyelarasan
# RNA-seq, dipilih lepas dari komposisi kohort ini.
MAPPED_READS_THRESHOLD = 0.80
# Kandidat lain HANYA untuk pelaporan konteks kepekaan (cohort_flow.json),
# TIDAK PERNAH dipakai memilih ambang final.
MAPPED_READS_THRESHOLD_SENSITIVITY_CANDIDATES = [0.70, 0.80, 0.90]
EXCLUDE_FFPE = True

# ---------------------------------------------------------------------------
# D2 -- Penyaringan gen bebas label (PRD §3 D2, §4.2; H2)
#
# DIKOREKSI B-01 (Fatal, design/06_audit_B_naskah.md): pembatasan
# protein_coding BUKAN bagian rancangan beku (00_kontrak §2 membekukan
# filter TANPA pembatasan jenis gen) dan mengubah definisi T2/T4 -- dua dari
# empat tingkat faktor transformasi yang sedang diuji. Rancangan PRIMER
# karenanya TIDAK membatasi protein_coding (28.442 gen pada kohort 830;
# jumlah pasti pada kohort final diukur ulang Fase 2 -- lihat DoD Fase 2
# rencana implementasi). Pembatasan protein_coding tetap tersedia sebagai
# FLAG untuk analisis tambahan yang MENUNGGU PERSETUJUAN PEMBIMBING sebelum
# dipakai sebagai rancangan primer (bukan default).
# ---------------------------------------------------------------------------
GENE_FILTER_MIN_COUNT = 10
GENE_FILTER_MIN_SAMPLE_FRAC = 0.05
GENE_FILTER_RESTRICT_PROTEIN_CODING = False  # PRIMER = naskah literal

# Menunggu persetujuan pembimbing (D2 lama); TIDAK dipakai matriks utama.
GENE_FILTER_RESTRICT_PROTEIN_CODING_PENDING_APPROVAL = True

# Aturan lama (sadar-label), HANYA untuk analisis kepekaan (§4.2 PRD),
# tidak pernah dipakai membangun matriks eksperimen utama.
LEGACY_GENE_FILTER_MIN_COUNT = 10
LEGACY_GENE_FILTER_MIN_CLASS_FRAC = 0.80

# ---------------------------------------------------------------------------
# D4 -- Ambang ekspresi diferensial, Tahap 1 seleksi fitur (PRD §3 D4; H4)
#
# DIKOREKSI B-03 (Tinggi): naskah menulis kriteria sebagai SARINGAN
# PASCA-HOC gabungan (02_bab2 baris 311-314, 03_bab3 baris 147):
# p_adj < 0,05 DAN |log2FC| >= 1,0 -- dua syarat diperiksa terpisah, BUKAN
# uji hipotesis formal tunggal. Rancangan PRIMER karenanya memakai saringan
# pasca-hoc, sesuai naskah literal. Uji formal (lfc_null + alt_hypothesis)
# tersedia sebagai flag analisis tambahan yang MENUNGGU PERSETUJUAN
# PEMBIMBING, bukan default.
# ---------------------------------------------------------------------------
DE_ALPHA = 0.05
DE_LFC_THRESHOLD = 1.0  # |log2FC| >= ambang ini, saringan PASCA-HOC (primer)
DE_USE_FORMAL_LFC_TEST = False  # PRIMER = saringan pasca-hoc (naskah literal)

# Menunggu persetujuan pembimbing (D4 lama); TIDAK dipakai matriks utama.
DE_FORMAL_LFC_TEST_PENDING_APPROVAL = True
DE_LFC_NULL = 1.0
DE_ALT_HYPOTHESIS = "greaterAbs"

# ---------------------------------------------------------------------------
# D11 -- RFE, Tahap 2 seleksi fitur (PRD §3 D11; mempertahankan naskah)
# ---------------------------------------------------------------------------
RFE_N_FEATURES_TARGET = 200  # d_select
# BUKAN 1 -- lihat PRD D11. Bertipe pecahan, sklearn.RFE menafsirkan step
# pecahan sebagai PROPORSI fitur dibuang per iterasi (bukan cacah mutlak),
# sehingga step=0.1 = "10% fitur per iterasi", terjemahan harfiah naskah
# `03_bab3_metodologi.tex` baris 148 / `02_bab2_landasan_teori.tex` baris 327
# (dikonfirmasi B-19 design/06_audit_B_naskah.md: string "step=" sendiri
# tidak pernah tertulis naskah, tetapi maknanya cocok persis).
RFE_STEP = 0.1
RFE_N_ESTIMATORS = 200
RFE_RANDOM_STATE = 42
RFE_N_JOBS = 1  # determinisme (C6 01_temuan_riset_kode.md)

# Analisis kepekaan d_select (§4.4 PRD)
RFE_SENSITIVITY_D_SELECT = [50, 200]

# ---------------------------------------------------------------------------
# D5 -- Struktur uji DE (PRD §3 D5; H10 opsi a)
# ---------------------------------------------------------------------------
PAM50_CLASSES = ["Luminal A", "Luminal B", "Basal-like", "HER2-enriched"]

# ---------------------------------------------------------------------------
# Faktor eksperimen (rancangan beku, TIDAK BOLEH diubah tanpa revisi naskah
# dan persetujuan pembimbing -- lihat kontrak riset §2)
# ---------------------------------------------------------------------------
TRANSFORM_LEVELS = ["vst", "log2_cpm", "median_ratio_log2", "raw"]  # T1..T4
SMOTE_LEVELS = [False, True]  # S0, S1
SMOTE_K_NEIGHBORS = 5
MODEL_LEVELS = ["svm", "rf", "knn", "mlp"]

N_OUTER_FOLDS = 5
N_INNER_FOLDS = 3

# D12 -- target awal R=3. G-benchmark mengukur satu outer fold lengkap dan
# melaporkan estimasi waktu; kode tidak menurunkan R secara otomatis. Setiap
# keputusan menjalankan R lain menghasilkan run_id yang berbeda.
N_REPEATS_TARGET = 3
N_REPEATS_FALLBACK_MIN = 1  # batas historis; tidak dipakai peluncur otomatis

# ---------------------------------------------------------------------------
# Kisi hiperparameter (identik Tabel 3.1 03_bab3_metodologi.tex)
# ---------------------------------------------------------------------------
HYPERPARAM_GRIDS: dict[str, dict[str, list]] = {
    "svm": {
        "estimator__C": [0.1, 1.0, 10.0, 100.0],
        "estimator__gamma": ["scale", "auto", 0.01, 0.001],
    },
    "rf": {
        "n_estimators": [100, 200, 500],
        "max_depth": [None, 10, 20],
        "max_features": ["sqrt", "log2"],
    },
    "knn": {
        "n_neighbors": [3, 5, 7, 9, 11],
        "weights": ["uniform", "distance"],
        "metric": ["euclidean", "manhattan"],
    },
    "mlp": {
        "hidden_layer_sizes": [(100,), (100, 50), (64, 32)],
        "alpha": [1e-4, 1e-3, 1e-2],
        "learning_rate_init": [1e-3, 1e-2],
    },
}

# D10 -- konfigurasi tetap MLP (bukan bagian kisi pencarian)
#
# CATATAN (A-14 design/05_audit_A_internal.md): dengan early_stopping=True,
# `n_iter_ < max_iter` TIDAK LAGI berarti "gagal konvergen" -- penghentian
# dini adalah kondisi berhenti NORMAL. Definisi `converged` yang benar:
# TIDAK ADA sklearn.exceptions.ConvergenceWarning terlempar selama fit()
# (warning ini hanya muncul bila max_iter tercapai TANPA kriteria toleransi
# maupun penghentian dini terpenuhi lebih dahulu). Implementasi penangkapan
# warning ada di models.py/orchestrator.py, bukan di sini.
#
# CATATAN KEDUA: SMOTE (D dari rancangan beku) berjalan SEBELUM pengklasifikasi
# dalam urutan pipeline, sehingga validation_fraction internal MLPClassifier
# (dipakai early_stopping) disisihkan dari data yang SUDAH memuat sampel
# sintetis SMOTE. Ini tidak membocorkan lipatan uji luar (semua tetap di
# dalam partisi latih), tetapi membuat kriteria penghentian dini kurang
# "murni" daripada bila disisihkan sebelum SMOTE -- dicatat sebagai
# keterbatasan yang diketahui, bukan diperbaiki (mengubahnya akan berarti
# memisah validation split di luar urutan Pipeline yang sudah dibekukan).
MLP_FIXED_PARAMS = dict(
    solver="adam",
    max_iter=500,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=10,
    tol=1e-4,
    random_state=42,
)

# D10 -- kalibrasi SVM (PRD §3 D10; H9)
SVM_CALIBRATION_CV = 3
SVM_CALIBRATION_ENSEMBLE = False

# ---------------------------------------------------------------------------
# Paralelisme (A-17 design/05_audit_A_internal.md: nilai ini sebelumnya
# tidak ditetapkan di mana pun, padahal seluruh anggaran DE bergantung
# padanya -- B4/B5 01_temuan_riset_kode.md).
# ---------------------------------------------------------------------------
PYDESEQ2_N_CPUS = int(os.environ.get("SKRIPSI_PYDESEQ2_N_CPUS", "6"))
# Bawaan 6, dikonfirmasi aman di Windows (B4, komentar lama usang) --
# ditimpa lewat variabel lingkungan SKRIPSI_PYDESEQ2_N_CPUS untuk mesin lain
# (mis. notebook Colab yang mendeteksi jumlah core sendiri). AMAN diubah:
# hanya memengaruhi waktu jalan, bukan hasil numerik (SKLEARN_N_JOBS dan
# RFE_N_JOBS di bawah tetap 1 untuk determinisme C6) -- bukan parameter
# rancangan beku. Nilai yang sungguh terpakai otomatis tercatat ke
# sessions/*.json pada run terkelola (orchestrator.py).
# Paralelisme SATU TINGKAT (D3/PRD §5): PyDESeq2 memakai N_CPUS di atas;
# GridSearchCV dan RandomForestClassifier/RFE berjalan n_jobs=1 (determinisme
# C6, dan menghindari oversubscription bersama PyDESeq2).
SKLEARN_N_JOBS = 1

# ---------------------------------------------------------------------------
# Metrik utama, ditetapkan di muka (naskah §2.7.1/§3.9)
# ---------------------------------------------------------------------------
PRIMARY_METRIC = "f1_macro"

# ---------------------------------------------------------------------------
# Reproduksibilitas
# ---------------------------------------------------------------------------
MASTER_SEED = 42


def repeat_seed(repeat_index: int) -> int:
    """Seed per pengulangan, diturunkan dari seed induk (PRD §5)."""
    return MASTER_SEED + repeat_index * 1000

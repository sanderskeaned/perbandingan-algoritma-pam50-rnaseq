"""Uji `pipeline/config.py` (flagged Rendah-23, audit A: hilang dari draf
pertama). Bukan uji NILAI SEMBARANG -- setiap assersi di sini adalah
REGRESI terhadap satu keputusan naskah/audit bernama, agar perubahan
konstanta rancangan beku yang tidak disengaja terdeteksi segera."""
from __future__ import annotations

import importlib
import os

from pipeline import config


def test_frozen_experimental_factors_shape():
    assert config.TRANSFORM_LEVELS == ["vst", "log2_cpm", "median_ratio_log2", "raw"]
    assert config.SMOTE_LEVELS == [False, True]
    assert config.MODEL_LEVELS == ["svm", "rf", "knn", "mlp"]
    assert len(config.PAM50_CLASSES) == 4
    n_cells = len(config.TRANSFORM_LEVELS) * len(config.SMOTE_LEVELS) * len(config.MODEL_LEVELS)
    assert n_cells == 32  # rancangan beku, kontrak riset §2


def test_nested_cv_fold_counts():
    assert config.N_OUTER_FOLDS == 5
    assert config.N_INNER_FOLDS == 3


def test_d2_primary_gene_filter_not_protein_coding_restricted():
    """B-01 Fatal (audit B): pembatasan protein_coding BUKAN rancangan
    beku -- PRIMER harus False, varian dibatasi hanya lewat flag
    menunggu-persetujuan terpisah."""
    assert config.GENE_FILTER_RESTRICT_PROTEIN_CODING is False
    assert config.GENE_FILTER_RESTRICT_PROTEIN_CODING_PENDING_APPROVAL is True


def test_d4_primary_de_uses_post_hoc_filter_not_formal_test():
    """B-03 Tinggi (audit B): saringan PASCA-HOC (p_adj + |log2FC| terpisah)
    adalah PRIMER; uji formal lfc_null/alt_hypothesis menunggu persetujuan."""
    assert config.DE_USE_FORMAL_LFC_TEST is False
    assert config.DE_FORMAL_LFC_TEST_PENDING_APPROVAL is True
    assert config.DE_ALPHA == 0.05
    assert config.DE_LFC_THRESHOLD == 1.0


def test_d3_qc_threshold_is_preregistered_value():
    """B-04 (audit B): ambang mutu 0,80 DITETAPKAN DI MUKA, bukan dipilih
    dari dampak observasi terhadap kelas HER2. Kandidat lain HANYA
    pelaporan konteks, tidak pernah dipilih."""
    assert config.MAPPED_READS_THRESHOLD == 0.80
    assert 0.80 in config.MAPPED_READS_THRESHOLD_SENSITIVITY_CANDIDATES
    assert config.EXCLUDE_FFPE is True


def test_rfe_step_is_fractional_proportion_not_integer_count():
    """B-19 (audit B): RFE_STEP pecahan (0,1) ditafsirkan sklearn sebagai
    PROPORSI 10% per iterasi, bukan cacah mutlak -- BUKAN 1."""
    assert config.RFE_STEP == 0.1
    assert isinstance(config.RFE_STEP, float)
    assert config.RFE_N_FEATURES_TARGET == 200


def test_d10_svm_calibration_and_mlp_fixed_params():
    assert config.SVM_CALIBRATION_CV == 3
    assert config.SVM_CALIBRATION_ENSEMBLE is False
    assert config.MLP_FIXED_PARAMS["solver"] == "adam"
    assert config.MLP_FIXED_PARAMS["early_stopping"] is True
    assert config.MLP_FIXED_PARAMS["max_iter"] == 500


def test_d12_repeat_count_not_hardcoded_as_final():
    """R=3 adalah target awal; R berbeda harus membuat identitas run baru."""
    assert config.N_REPEATS_TARGET == 3
    assert config.N_REPEATS_FALLBACK_MIN == 1


def test_single_level_parallelism_no_oversubscription():
    """PRD §5: paralelisme SATU TINGKAT -- PyDESeq2 memakai banyak inti,
    sklearn/RFE/GridSearchCV n_jobs=1 (determinisme C6, hindari oversubscription)."""
    assert config.SKLEARN_N_JOBS == 1
    assert config.RFE_N_JOBS == 1
    assert config.PYDESEQ2_N_CPUS >= 1


def test_primary_metric_preregistered():
    assert config.PRIMARY_METRIC == "f1_macro"


def test_pydeseq2_n_cpus_default_unchanged_without_env_var(monkeypatch):
    """Bawaan 6 tetap tidak berubah bila SKRIPSI_PYDESEQ2_N_CPUS tidak
    disetel -- perilaku laptop/komputer kampus HARUS identik seperti
    sebelum override ditambahkan (untuk Colab)."""
    with monkeypatch.context() as env:
        env.delenv("SKRIPSI_PYDESEQ2_N_CPUS", raising=False)
        assert importlib.reload(config).PYDESEQ2_N_CPUS == 6
    importlib.reload(config)


def test_pydeseq2_n_cpus_overridable_via_env_var(monkeypatch):
    """SKRIPSI_PYDESEQ2_N_CPUS menimpa bawaan -- knob infrastruktur untuk
    mesin lain (mis. notebook Colab yang mendeteksi core sendiri), AMAN
    karena hanya memengaruhi waktu jalan, bukan hasil numerik (SKLEARN_N_JOBS/
    RFE_N_JOBS tetap 1)."""
    with monkeypatch.context() as env:
        env.setenv("SKRIPSI_PYDESEQ2_N_CPUS", "3")
        assert importlib.reload(config).PYDESEQ2_N_CPUS == 3
    importlib.reload(config)


def test_repeat_seed_deterministic_and_distinct():
    seeds = [config.repeat_seed(i) for i in range(config.N_REPEATS_TARGET)]
    assert len(set(seeds)) == len(seeds)  # tidak ada tabrakan
    assert config.repeat_seed(0) == config.MASTER_SEED
    assert config.repeat_seed(1) == config.repeat_seed(0) + 1000

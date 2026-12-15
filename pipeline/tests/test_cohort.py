"""Uji `pipeline/cohort.py` (Fase 1 rencana implementasi).

Dijalankan pada DATA NYATA proyek (bukan data buatan) karena kasus regresi
A7.6 dan F2 hanya bermakna terhadap kohort TCGA-BRCA sesungguhnya. Ini
konsisten dengan §4 rencana implementasi butir 3 (uji regresi bernama)."""
from __future__ import annotations

import pandas as pd
import pytest

from pipeline.cohort import curate_cohort, load_inputs
from pipeline.config import PROJECT_ROOT, DATA_RAW_DIR


@pytest.fixture(scope="module")
def raw_inputs():
    return load_inputs(DATA_RAW_DIR)


@pytest.fixture(scope="module")
def cohort_result(raw_inputs):
    manifest, labels, gdc_metadata = raw_inputs
    return curate_cohort(manifest, labels, gdc_metadata)


def test_cohort_size_before_qc_is_819(raw_inputs):
    """A2/A7.3 01_temuan_riset_kode.md: 819 pasien setelah dedup, SEBELUM
    ambang mutu tambahan (D3)."""
    manifest, labels, gdc_metadata = raw_inputs
    sample_meta, flow = curate_cohort(
        manifest, labels, gdc_metadata,
        mapped_reads_threshold=0.0,  # nonaktifkan ambang mutu
        exclude_ffpe=False,
    )
    dedup_stage = next(s for s in flow["stages"] if s["tahap"] == "dedup_tingkat_pasien")
    assert dedup_stage["n"] == 819


def test_dedup_avoids_old_buggy_pick_A7_6(raw_inputs):
    """Regresi A7.6: kode lama memilih file_id leksikografis terkecil, yang
    pada dua kasus memilih replikat bermutu lebih buruk pada KEDUA metrik
    (ukuran pustaka maupun proporsi bacaan terpeta). Aturan naskah literal
    (bacaan terpetakan tertinggi, B-05) harus memilih kandidat dengan
    mapped_reads tertinggi -- bukan file_id terkecil."""
    manifest, labels, gdc_metadata = raw_inputs
    sample_meta, flow = curate_cohort(
        manifest, labels, gdc_metadata,
        mapped_reads_threshold=0.0, exclude_ffpe=False,
    )
    trail_by_patient = {e["patient_barcode"]: e for e in flow["dedup_audit_trail"]}

    for patient in ["TCGA-A7-A13D", "TCGA-A7-A0DB"]:
        assert patient in trail_by_patient, f"{patient} seharusnya punya >1 kandidat"
        entry = trail_by_patient[patient]
        # PENTING: sample_barcode BUKAN kunci unik di sini -- dua kandidat
        # dapat berbagi nama sama (dua file_id berbeda, satu sample_barcode
        # yang sama, mis. akibat resekuensing). Jangan bentuk dict berkunci
        # sample_barcode (akan diam-diam menimpa satu kandidat dengan yang
        # lain bernama sama -- ini bug nyata yang sempat lolos di versi
        # pertama uji ini). Verifikasi langsung ke baris yang TERSIMPAN.
        max_val = max(c["mapped_reads"] for c in entry["candidates"])
        row = sample_meta[sample_meta["patient_barcode"] == patient]
        assert len(row) == 1
        assert row["mapped_reads"].iloc[0] == max_val, (
            f"{patient}: tersimpan mapped_reads={row['mapped_reads'].iloc[0]}, "
            f"padahal kandidat tertinggi adalah {max_val}"
        )


def test_no_duplicate_patients_in_final(cohort_result):
    sample_meta, flow = cohort_result
    assert sample_meta["patient_barcode"].is_unique


def test_no_ffpe_in_final(cohort_result):
    sample_meta, flow = cohort_result
    assert not (sample_meta["preservation_method"] == "FFPE").any()


def test_qc_threshold_is_preregistered_not_selected(cohort_result):
    """B-04: ambang mutu HARUS ditetapkan di muka, bukan dipilih dari
    dampaknya. Verifikasi kandidat lain hanya muncul sebagai KONTEKS
    kepekaan, tidak pernah menjadi ambang final yang dipakai."""
    from pipeline.config import MAPPED_READS_THRESHOLD
    sample_meta, flow = cohort_result
    assert flow["ambang_mutu_ditetapkan_di_muka"] == MAPPED_READS_THRESHOLD
    report = flow["ambang_mutu_kandidat_konteks_kepekaan"]
    assert len(report) == 3  # tiga kandidat konteks 0.70/0.80/0.90
    for row in report:
        assert "her2_n" in row
        assert "qualifies" not in row  # bukan kriteria pemilihan
    thresholds = [r["threshold"] for r in report]
    assert thresholds == sorted(thresholds)


def test_final_cohort_all_primary_tumor_and_labeled(cohort_result):
    sample_meta, flow = cohort_result
    assert sample_meta["pam50_4class"].notna().all()
    assert len(sample_meta) > 0


def test_cohort_flow_json_serializable(cohort_result, tmp_path):
    from pipeline.cohort import write_cohort_flow
    sample_meta, flow = cohort_result
    write_cohort_flow(flow, tmp_path)
    assert (tmp_path / "cohort_flow.json").exists()
    import json
    reloaded = json.load(open(tmp_path / "cohort_flow.json", encoding="utf-8"))
    assert reloaded["ambang_mutu_ditetapkan_di_muka"] == flow["ambang_mutu_ditetapkan_di_muka"]


def test_workflow_type_uniform_documented(raw_inputs):
    """Dokumentasi empiris: kriteria ketiga naskah (alur GDC termutakhir)
    TIDAK mendiskriminasi pada kohort ini karena seluruh berkas berworkflow
    sama. Bila ini pernah gagal, berarti kohort berubah dan kriteria ketiga
    perlu diperiksa ulang keberlakuannya."""
    manifest, labels, gdc_metadata = raw_inputs
    assert gdc_metadata["analysis.workflow_type"].nunique() == 1

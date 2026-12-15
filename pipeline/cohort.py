"""Kurasi kohort dan kendali mutu (PRD §4.1, rencana implementasi Fase 1).

REVISI PASCA-AUDIT (5 September 2026, temuan B-04 dan B-05
`design/06_audit_B_naskah.md`):

1. Deduplikasi kini memakai aturan naskah SECARA LITERAL
   (`03_bab3_metodologi.tex` baris 52-57): tumor primer -> label sahih ->
   alur pemrosesan GDC termutakhir -> bacaan terpetakan tertinggi. Kriteria
   ketiga (alur pemrosesan) EMPIRIS TERBUKTI TIDAK MENDISKRIMINASI pada
   kohort ini -- seluruh 1.111 berkas berworkflow_type "STAR - Counts"
   identik (diverifikasi 5 September 2026) -- sehingga dalam praktik
   penentunya selalu kriteria keempat. "Vial A" dan "ukuran pustaka total"
   pada draf sebelumnya BUKAN aturan naskah dan sudah dibuang.
2. Ambang mutu bacaan-terpeta (D3) kini DITETAPKAN DI MUKA (0,80, konvensi
   umum kendali mutu penyelarasan RNA-seq), BUKAN dipilih berdasarkan
   dampaknya terhadap kelas HER2-enriched -- naskah menuntut disiplin ini
   secara eksplisit (`02_bab2_landasan_teori.tex` baris 197: "Ambang ...
   ditetapkan di muka dan dijustifikasi lepas dari komposisi kohort yang
   teramati"). Kandidat lain tetap dihitung dan dilaporkan sebagai KONTEKS
   kepekaan, bukan sebagai dasar pemilihan.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from pipeline.config import (
    EXCLUDE_FFPE,
    EXPECTED_COHORT_SIZE_AFTER_DEDUP,
    MAPPED_READS_THRESHOLD,
    MAPPED_READS_THRESHOLD_SENSITIVITY_CANDIDATES,
    PAM50_CLASSES,
)

logger = logging.getLogger(__name__)

# Kolom gdc_file_metadata.tsv (lihat data/raw/tcga_brca/GDC_METADATA_README.md).
_GDC_COLS = {
    "file_id": "file_id",
    "sample_type": "cases.0.samples.0.sample_type",
    "preservation_method": "cases.0.samples.0.preservation_method",
    "mapped_reads": "analysis.input_files.0.proportion_reads_mapped",
    "read_length": "analysis.input_files.0.average_read_length",
    "workflow_type": "analysis.workflow_type",
    "aliquot_submitter_id": "cases.0.samples.0.portions.0.analytes.0.aliquots.0.submitter_id",
}


def _plate(aliquot_submitter_id: str) -> str:
    """Segmen plat pada barcode aliquot penuh, mis. '...-11R-A277-07' -> 'A277'."""
    if not isinstance(aliquot_submitter_id, str):
        return ""
    parts = aliquot_submitter_id.split("-")
    return parts[-2] if len(parts) >= 2 else ""


def _dedup_patient_level(joined: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Deduplikasi tingkat pasien MENGIKUTI NASKAH SECARA LITERAL (D1 PRD,
    dikoreksi B-05 `design/06_audit_B_naskah.md`):
    tumor primer -> label sahih -> alur GDC termutakhir -> bacaan terpetakan
    tertinggi.

    `joined` sudah difilter ke tumor primer + berlabel 4 kelas SERTA sudah
    memuat kolom `mapped_reads` dan `workflow_type` dari metadata GDC
    sebelum dipanggil (dedup butuh metadata ini SEBELUM keputusan, tidak
    setelahnya seperti draf sebelumnya)."""
    audit_trail = []
    kept_rows = []
    for patient, group in joined.groupby("patient_barcode"):
        if len(group) == 1:
            kept_rows.append(group.iloc[0])
            continue

        n_workflows = group["workflow_type"].nunique()
        if n_workflows > 1:
            # Kriteria ketiga naskah BENAR-BENAR mendiskriminasi di sini --
            # jalur ini belum pernah teramati pada kohort saat ini (seluruh
            # 1.111 berkas satu workflow_type), tetapi disediakan agar aturan
            # tetap literal bila kohort berubah.
            latest_workflow = group["workflow_type"].mode().iloc[0]
            group = group[group["workflow_type"] == latest_workflow]

        group_sorted = group.sort_values("mapped_reads", ascending=False)
        chosen = group_sorted.iloc[0]
        kept_rows.append(chosen)
        audit_trail.append({
            "patient_barcode": patient,
            "n_workflow_types": int(n_workflows),
            "candidates": [
                {"sample_barcode": row["sample_barcode"],
                 "mapped_reads": float(row["mapped_reads"])}
                for _, row in group.iterrows()
            ],
            "chosen": chosen["sample_barcode"],
        })

    result = pd.DataFrame(kept_rows).reset_index(drop=True)
    return result, audit_trail


def _report_sensitivity_thresholds(
    df: pd.DataFrame, candidates: list[float],
) -> list[dict]:
    """Laporkan dampak ambang KANDIDAT sebagai konteks kepekaan SAJA.
    TIDAK dipakai memilih ambang final (B-04) -- ambang final sudah
    ditetapkan di muka sebagai MAPPED_READS_THRESHOLD (config.py)."""
    report = []
    for thr in sorted(candidates):
        kept = df[df["mapped_reads"] >= thr]
        by_class = kept["pam50_4class"].value_counts().to_dict()
        report.append({
            "threshold": thr,
            "n_total": len(kept),
            "n_by_class": {c: int(by_class.get(c, 0)) for c in PAM50_CLASSES},
            "her2_n": int(by_class.get("HER2-enriched", 0)),
        })
    return report


def curate_cohort(
    manifest: pd.DataFrame,
    labels: pd.DataFrame,
    gdc_metadata: pd.DataFrame,
    mapped_reads_threshold: float = MAPPED_READS_THRESHOLD,
    sensitivity_candidates: list[float] | None = None,
    exclude_ffpe: bool = EXCLUDE_FFPE,
) -> tuple[pd.DataFrame, dict]:
    """Lihat kontrak lengkap di rencana implementasi §2 Fase 1 (direvisi
    pasca-audit; lihat catatan modul)."""
    if sensitivity_candidates is None:
        sensitivity_candidates = MAPPED_READS_THRESHOLD_SENSITIVITY_CANDIDATES

    flow: dict = {"stages": [], "ambang_mutu_ditetapkan_di_muka": mapped_reads_threshold}

    n_downloaded = len(manifest)
    flow["stages"].append({"tahap": "terunduh", "n": n_downloaded})

    labeled = labels[labels["pam50_4class"].notna() & (labels["pam50_4class"] != "")].copy()
    flow["stages"].append({"tahap": "berlabel_4_kelas", "n": len(labeled)})

    joined = labeled.merge(
        manifest[["file_id", "sample_type"]], on="file_id", how="left",
    )
    n_not_primary = (joined["sample_type"] != "Primary Tumor").sum()
    if n_not_primary:
        logger.warning("%d baris bukan tumor primer, dibuang", n_not_primary)
    joined = joined[joined["sample_type"] == "Primary Tumor"].reset_index(drop=True)

    gdc = gdc_metadata.rename(columns={v: k for k, v in _GDC_COLS.items()})
    joined = joined.merge(
        gdc[["file_id", "mapped_reads", "workflow_type",
             "preservation_method", "aliquot_submitter_id"]],
        on="file_id", how="left",
    )

    deduped, audit_trail = _dedup_patient_level(joined)
    flow["stages"].append({
        "tahap": "dedup_tingkat_pasien", "n": len(deduped),
        "pasien_bervial_ganda": len(audit_trail),
    })
    if len(deduped) != EXPECTED_COHORT_SIZE_AFTER_DEDUP:
        logger.warning(
            "Kohort setelah dedup = %d, berbeda dari perkiraan riset %d",
            len(deduped), EXPECTED_COHORT_SIZE_AFTER_DEDUP,
        )

    ffpe_mask = deduped["preservation_method"] == "FFPE"
    n_ffpe = int(ffpe_mask.sum())
    merged = deduped[~ffpe_mask].reset_index(drop=True) if exclude_ffpe else deduped
    flow["stages"].append({
        "tahap": "buang_ffpe", "n": len(merged), "n_ffpe_dibuang": n_ffpe,
    })

    flow["ambang_mutu_kandidat_konteks_kepekaan"] = _report_sensitivity_thresholds(
        merged, sensitivity_candidates,
    )

    final = merged[merged["mapped_reads"] >= mapped_reads_threshold].reset_index(drop=True)
    flow["stages"].append({"tahap": "lolos_ambang_mutu", "n": len(final)})

    flow["distribusi_kelas_final"] = final["pam50_4class"].value_counts().to_dict()
    flow["dedup_audit_trail"] = audit_trail

    keep_cols = [
        "file_id", "patient_barcode", "sample_barcode",
        "pam50_4class", "mapped_reads", "preservation_method",
        "aliquot_submitter_id",
    ]
    sample_meta_final = final[[c for c in keep_cols if c in final.columns]].copy()
    sample_meta_final["plate"] = sample_meta_final["aliquot_submitter_id"].map(_plate)
    sample_meta_final["file_name"] = sample_meta_final["file_id"].map(
        labels.set_index("file_id")["file_name"]
    )

    return sample_meta_final, flow


def load_inputs(data_raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Muat tiga sumber mentah dari data/raw/tcga_brca/."""
    tcga_dir = data_raw_dir / "tcga_brca"
    manifest = pd.read_csv(tcga_dir / "manifest.csv")
    labels = pd.read_csv(tcga_dir / "pam50_labels.csv")
    gdc_metadata = pd.read_csv(tcga_dir / "gdc_file_metadata.tsv", sep="\t")
    return manifest, labels, gdc_metadata


def write_cohort_flow(flow: dict, results_dir: Path) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "cohort_flow.json", "w", encoding="utf-8") as f:
        json.dump(flow, f, indent=2, ensure_ascii=False)

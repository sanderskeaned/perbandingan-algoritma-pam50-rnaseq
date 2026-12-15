"""Pengambilan/pembaruan `data/raw/tcga_brca/gdc_file_metadata.tsv` (opsional
-- artefak sudah ada dari fase riset Simpul F, lihat `GDC_METADATA_README.md`;
modul ini hanya dipakai bila berkas itu hilang atau perlu dimutakhirkan).

Mereplikasi PERSIS permintaan yang didokumentasikan di
`data/raw/tcga_brca/GDC_METADATA_README.md` dan `gdc_file_metadata_query.json`
(diverifikasi ulang terhadap isi berkas itu, bukan ditebak): satu `POST
https://api.gdc.cancer.gov/files` berisi SELURUH `file_id` manifest sekaligus
(tanpa penghalamanan -- 1.111 berkas selesai 2,7 detik pada percobaan asli).

Dua jebakan yang sudah ditemukan fase riset dan dihindari di sini:
`expand`/`fields` GDC harus STRING dipisah koma (bukan senarai Python
diserialisasi apa adanya), dan `cases.samples.is_ffpe` tidak dikenali API
(dipakai `preservation_method` sebagai gantinya, sudah tercermin di daftar
`fields` di bawah)."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
import requests

from pipeline.config import DATA_RAW_DIR

logger = logging.getLogger(__name__)

GDC_FILES_ENDPOINT = "https://api.gdc.cancer.gov/files"

# PERSIS `gdc_file_metadata_query.json` fields (diverifikasi terhadap
# berkas asli, bukan ditulis ulang dari ingatan).
GDC_FIELDS = (
    "file_id,"
    "cases.submitter_id,"
    "cases.samples.submitter_id,"
    "cases.samples.sample_type,"
    "cases.samples.preservation_method,"
    "cases.samples.tissue_type,"
    "cases.samples.portions.analytes.aliquots.submitter_id,"
    "cases.samples.portions.analytes.aliquots.source_center,"
    "analysis.workflow_type,"
    "analysis.input_files.average_read_length,"
    "analysis.input_files.proportion_reads_mapped,"
    "analysis.input_files.proportion_reads_duplicated"
)


def build_query(file_ids: list[str]) -> dict:
    """Badan permintaan POST, identik struktur `gdc_file_metadata_query.json`."""
    return {
        "filters": {"op": "in", "content": {"field": "file_id", "value": file_ids}},
        "fields": GDC_FIELDS,
        "format": "TSV",
        "size": max(len(file_ids), 1),
    }


def fetch_gdc_file_metadata(file_ids: list[str], timeout: int = 60) -> pd.DataFrame:
    """Satu permintaan POST, seluruh `file_ids` sekaligus (tanpa
    penghalamanan -- terbukti bekerja untuk 1.111 berkas pada percobaan
    asli). Mengembalikan DataFrame TSV apa adanya dari GDC."""
    query = build_query(file_ids)
    response = requests.post(GDC_FILES_ENDPOINT, json=query, timeout=timeout)
    response.raise_for_status()

    from io import StringIO
    df = pd.read_csv(StringIO(response.text), sep="\t")
    logger.info("GDC mengembalikan %d baris untuk %d file_id diminta", len(df), len(file_ids))
    return df


def update_gdc_metadata_cache(manifest_path: Path | None = None, out_dir: Path | None = None) -> Path:
    """Ambil ulang metadata GDC untuk seluruh `file_id` di `manifest.csv`,
    timpa `gdc_file_metadata.tsv` dan `gdc_file_metadata_query.json` --
    DIPANGGIL MANUAL bila berkas hilang atau naik versi; TIDAK dipanggil
    otomatis oleh `cohort.py` (artefak yang sudah ada dianggap tepercaya,
    D-tidak-berubah kecuali diminta eksplisit)."""
    tcga_dir = out_dir or (DATA_RAW_DIR / "tcga_brca")
    manifest_path = manifest_path or (tcga_dir / "manifest.csv")

    manifest = pd.read_csv(manifest_path)
    file_ids = manifest["file_id"].tolist()

    query = build_query(file_ids)
    query_path = tcga_dir / "gdc_file_metadata_query.json"
    with open(query_path, "w", encoding="utf-8") as f:
        json.dump(query, f)

    df = fetch_gdc_file_metadata(file_ids)
    out_path = tcga_dir / "gdc_file_metadata.tsv"
    df.to_csv(out_path, sep="\t", index=False)
    logger.info("Metadata GDC diperbarui: %s (%d baris)", out_path, len(df))
    return out_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    update_gdc_metadata_cache()

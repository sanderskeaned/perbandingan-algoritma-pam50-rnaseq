"""Susun empat berkas masukan eksperimen dari berkas STAR-Counts GDC.

Kohort dikurasi oleh `pipeline/cohort.py` dan hitungannya dibaca oleh
`pipeline/io_raw.py`; skrip ini hanya memanggil keduanya, menyimpan hasilnya,
lalu membandingkan SHA-256 dengan masukan yang tercatat pada eksperimen.

Jalankan setelah berkas mentah terunduh (lihat README.md):
    uv run python siapkan_data.py
"""
from __future__ import annotations

import hashlib
import json
import logging

from pipeline.cohort import curate_cohort, load_inputs
from pipeline.config import DATA_PROCESSED_DIR, DATA_RAW_DIR, PROJECT_ROOT
from pipeline.io_raw import load_raw_matrix

MANIFEST = PROJECT_ROOT / "hasil" / "3b1288132dc6759aa78a" / "run_manifest.json"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    sample_meta, flow = curate_cohort(*load_inputs(DATA_RAW_DIR))
    for tahap in flow["stages"]:
        print(f"{tahap['tahap']}: {tahap['n']}")

    counts, gene_meta = load_raw_matrix(sample_meta.to_dict("records"))
    labels = sample_meta.set_index("sample_barcode")["pam50_4class"].to_frame()

    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    berkas = {
        "counts": DATA_PROCESSED_DIR / "counts_raw_n800.parquet",
        "gene_meta": DATA_PROCESSED_DIR / "gene_meta_n800.parquet",
        "labels": DATA_PROCESSED_DIR / "labels_n800.parquet",
        "sample_meta": DATA_PROCESSED_DIR / "sample_meta_final.parquet",
    }
    counts.to_parquet(berkas["counts"])
    gene_meta.to_parquet(berkas["gene_meta"])
    labels.to_parquet(berkas["labels"])
    sample_meta.to_parquet(berkas["sample_meta"])

    tercatat = json.loads(MANIFEST.read_text(encoding="utf-8"))["contract"]["inputs"]
    for nama, path in berkas.items():
        sama = hashlib.sha256(path.read_bytes()).hexdigest() == tercatat[nama]["sha256"]
        print(f"{path.name}: {'sama dengan' if sama else 'BERBEDA dari'} masukan eksperimen")


if __name__ == "__main__":
    main()

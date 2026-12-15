"""G-cache-jumlah-partisi (PRD §6, Keras): TEPAT 4 pemanggilan NYATA fungsi
di balik cache tingkat-1 `_fit_de_and_rfe_cached` per lipatan luar (satu per
partisi latih: 3 dalam + 1 luar). 1 berarti KEBOCORAN -- kunci cache keliru
mengikat pada identitas lipatan luar, bukan konten partisi latih dalam.

Memakai ulang hasil pengukuran `g_cache_de_count.py` (satu eksekusi DESeq2
nyata dipakai untuk KEDUA gerbang, lihat `_common.measure_partition_and_de_counts`)
bila skrip itu baru saja dijalankan pada sesi yang sama; jika tidak ada,
mengukur ulang dari awal secara mandiri (skrip ini tetap berdiri sendiri)."""
from __future__ import annotations

import json
import logging
import joblib

from pipeline.config import RESULTS_DIR
from pipeline.gates._common import (
    gate_fingerprint, gate_session, measure_partition_and_de_counts, record_gate_result,
)
from pipeline.orchestrator import build_outer_folds, load_full_cohort

logger = logging.getLogger(__name__)

_SCRATCH_PATH_NAME = ".cache_count_measurement.json"


def main() -> int:
    logging.basicConfig(level=logging.INFO)
    scratch_path = RESULTS_DIR / _SCRATCH_PATH_NAME

    counts, labels, patient_barcode = load_full_cohort()
    outer_folds = build_outer_folds(counts, labels, patient_barcode, seed=42)
    train_idx, _test_idx = outer_folds[0]
    X_train_outer = counts.loc[train_idx]
    y_train_outer = labels.loc[train_idx]
    measurement = None
    if scratch_path.exists() and gate_session() != "standalone":
        saved = json.loads(scratch_path.read_text(encoding="utf-8"))
        if (saved.get("gate_session_id") == gate_session() and
                saved.get("run_fingerprint") == gate_fingerprint(RESULTS_DIR) and
                saved.get("input_hash") == joblib.hash((X_train_outer, y_train_outer))):
            measurement = saved
    if measurement is None:
        logger.info("Tidak ada pengukuran tersimpan, mengukur mandiri: %d sampel", len(train_idx))
        measurement = measure_partition_and_de_counts(X_train_outer, y_train_outer)

    n_partition_calls = measurement["n_partition_func_calls"]
    passed = (n_partition_calls == 4)
    details = {
        **measurement,
        "harapan": 4,
        "catatan": "1 berarti kebocoran kunci cache lintas partisi latih dalam",
    }
    record_gate_result("G-cache-jumlah-partisi", passed, "Keras", details, RESULTS_DIR)
    print(f"[G-cache-jumlah-partisi] lulus={passed} | n_partition_func_calls={n_partition_calls} (harapan 4)")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

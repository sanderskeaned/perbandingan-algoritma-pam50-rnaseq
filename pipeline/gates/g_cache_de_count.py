"""G-cache-jumlah-DE (PRD §6, Keras; mitigasi R13): TEPAT 16 pemanggilan
NYATA `dds.deseq2()` per (pengulangan, lipatan luar) -- 4 partisi latih (3
dalam + 1 luar) x 4 kontras Wald OvR. 64 berarti cache tingkat-1 TIDAK
dipakai bersama keempat tau (setiap tau memicu DE-nya sendiri, salah)."""
from __future__ import annotations

import json
import logging

from pipeline.config import RESULTS_DIR
from pipeline.gates._common import atomic_json, measure_partition_and_de_counts, record_gate_result
from pipeline.orchestrator import build_outer_folds
from pipeline.orchestrator import load_full_cohort

logger = logging.getLogger(__name__)

_SCRATCH_PATH_NAME = ".cache_count_measurement.json"


def main() -> int:
    logging.basicConfig(level=logging.INFO)
    counts, labels, patient_barcode = load_full_cohort()

    # Satu lipatan luar NYATA (seed sembarang tetap, hanya untuk memicu
    # jalur kode -- bukan bagian eksekusi matriks resmi).
    outer_folds = build_outer_folds(counts, labels, patient_barcode, seed=42)
    train_idx, _test_idx = outer_folds[0]
    X_train_outer = counts.loc[train_idx]
    y_train_outer = labels.loc[train_idx]

    logger.info("Mengukur pada partisi latih luar nyata: %d sampel", len(train_idx))
    measurement = measure_partition_and_de_counts(X_train_outer, y_train_outer)

    scratch_path = RESULTS_DIR / _SCRATCH_PATH_NAME
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    atomic_json(scratch_path, measurement)

    n_deseq2 = measurement["n_deseq2_calls"]
    passed = (n_deseq2 == 16)
    details = {
        **measurement,
        "harapan": 16,
        "catatan": "64 berarti cache tingkat-1 tidak dipakai bersama keempat tau (R13)",
    }
    record_gate_result("G-cache-jumlah-DE", passed, "Keras", details, RESULTS_DIR)
    print(f"[G-cache-jumlah-DE] lulus={passed} | n_deseq2_calls={n_deseq2} (harapan 16)")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

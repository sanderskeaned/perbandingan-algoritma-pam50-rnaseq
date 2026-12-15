"""G-label-acak (PRD §6, Keras; mitigasi R3 kebocoran senyap): satu sel
matriks PENUH pada data nyata, lewat `orchestrator.run_cell` sesungguhnya,
dengan y DIACAK. Bila ada kebocoran (mis. seleksi fitur/DE melihat label uji,
atau standardizer terlatih dari seluruh data bukan hanya latih), F1_macro
akan jauh di atas taraf kebetulan meski labelnya acak.

Toleransi: PRD menulis "F1_macro ~ 0,25 +/- toleransi" untuk EMPAT kelas
seimbang. Kohort nyata TIDAK seimbang (411/191/135/63) dan permutasi label
mempertahankan frekuensi marginal itu, sehingga taraf kebetulan sesungguhnya
sedikit di bawah 0,25 (F1 kelas minoritas cenderung kolaps). Gerbang ini
karenanya memeriksa rentang longgar [0,10 ; 0,40] -- cukup ketat untuk
menangkap kebocoran BESAR (yang akan mendorong F1 jauh di atas 0,4), tidak
dimaksudkan sebagai uji statistik presisi tinggi."""
from __future__ import annotations

import logging

import numpy as np

from pipeline.config import RESULTS_DIR
from pipeline.gates._common import fresh_scratch, isolated_gate_cache, record_gate_result
from pipeline.orchestrator import build_outer_folds, load_full_cohort, run_cell

logger = logging.getLogger(__name__)

F1_LOWER_BOUND = 0.10
F1_UPPER_BOUND = 0.40

# tau=median_ratio_log2 (tanpa biaya VST) + model=rf (tanpa GridSearchCV
# sensitif skala, grid relatif murah) -- representatif tanpa memboroskan
# waktu gerbang; pilihan sel TIDAK memengaruhi validitas uji (leakage
# adalah properti PIPELINE, bukan properti model/tau tertentu).
GATE_TAU = "median_ratio_log2"
GATE_MODEL = "rf"


def main() -> int:
    logging.basicConfig(level=logging.INFO)
    counts, labels, patient_barcode = load_full_cohort()

    outer_folds = build_outer_folds(counts, labels, patient_barcode, seed=42)
    train_idx, test_idx = outer_folds[0]
    X_train, y_train = counts.loc[train_idx], labels.loc[train_idx]
    X_test, y_test = counts.loc[test_idx], labels.loc[test_idx]

    rng = np.random.default_rng(2026)
    y_train_shuffled = y_train.sample(frac=1.0, random_state=rng.integers(1 << 31)).set_axis(y_train.index)
    y_test_shuffled = y_test.sample(frac=1.0, random_state=rng.integers(1 << 31)).set_axis(y_test.index)

    scratch_dir = fresh_scratch("g_random_label", RESULTS_DIR)

    logger.info(
        "Menjalankan sel label-acak: tau=%s model=%s, n_train=%d n_test=%d",
        GATE_TAU, GATE_MODEL, len(X_train), len(X_test),
    )
    with isolated_gate_cache(RESULTS_DIR):
        result = run_cell(
            repeat=0, outer_fold=0, tau=GATE_TAU, smote=False, model_name=GATE_MODEL,
            X_train=X_train, y_train=y_train_shuffled, X_test=X_test, y_test=y_test_shuffled,
            results_dir=scratch_dir,
        )

    if result is None or result.status != "selesai":
        details = {
            "status": result.status if result else "tidak_dijalankan",
            "error_message": result.error_message if result else None,
        }
        record_gate_result("G-label-acak", False, "Keras", details, RESULTS_DIR)
        print(f"[G-label-acak] lulus=False | sel gagal dijalankan: {details}")
        return 1

    f1_macro = result.metrics["f1_macro"]
    passed = F1_LOWER_BOUND <= f1_macro <= F1_UPPER_BOUND
    details = {
        "f1_macro": f1_macro, "metrics_lengkap": result.metrics,
        "rentang_taraf_kebetulan": [F1_LOWER_BOUND, F1_UPPER_BOUND],
        "tau": GATE_TAU, "model": GATE_MODEL,
        "n_train": len(X_train), "n_test": len(X_test),
        "interpretation": "A coarse negative control on one configuration; passing does not prove absence of leakage.",
    }
    record_gate_result("G-label-acak", passed, "Keras", details, RESULTS_DIR)
    print(f"[G-label-acak] lulus={passed} | f1_macro={f1_macro:.4f} (rentang {F1_LOWER_BOUND}-{F1_UPPER_BOUND})")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

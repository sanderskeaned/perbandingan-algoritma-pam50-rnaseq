"""Latih model untuk aplikasi demo laporan subtipe PAM50.

Model demo memakai konfigurasi dengan rerata F1-makro tertinggi pada
Tabel 4.2 (T1 VST, S1 SMOTE, SVM RBF terkalibrasi). Pipeline, kisi
hiperparameter, dan validasi silang dalamnya diambil langsung dari
`pipeline/orchestrator.py`, jadi tidak ada langkah yang ditulis ulang.

Dua belas pasien (tiga per kelas, dipilih acak dengan seed induk) disisihkan
sebelum pelatihan. Merekalah contoh di aplikasi: model tidak pernah melihat
hitungan maupun label mereka. Model dilatih pada 788 pasien sisanya.

Demo ini di luar RM1 dan RM2. Angka kinerja yang dikutip aplikasi tetap
berasal dari validasi silang bersarang skripsi, bukan dari model ini.

Jalankan dari akar proyek (lama, sekitar 1-2 jam di CPU):
    .venv/Scripts/python.exe demo/latih_model_demo.py
"""
from __future__ import annotations

import json
import logging
import platform
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sklearn.base import clone  # noqa: E402
from sklearn.model_selection import GridSearchCV  # noqa: E402

from pipeline import config  # noqa: E402
from pipeline.orchestrator import (  # noqa: E402
    CODE_VERSION, _inner_cv, build_param_grid, build_pipeline, load_full_cohort,
)

OUT_DIR = Path(__file__).resolve().parent / "model"
TAU, SMOTE_ON, MODEL = "vst", True, "svm"
N_HOLDOUT_PER_CLASS = 3


def pilih_pasien_contoh(labels: pd.Series) -> list[str]:
    """Tiga sampel per kelas, acak dengan seed induk, urutan kelas tetap."""
    rng = np.random.default_rng(config.MASTER_SEED)
    chosen: list[str] = []
    for cls in config.PAM50_CLASSES:
        pool = sorted(labels.index[labels == cls])
        chosen += sorted(rng.choice(pool, size=N_HOLDOUT_PER_CLASS, replace=False).tolist())
    return chosen


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(OUT_DIR / "latih_model_demo.log", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    log = logging.getLogger("latih_model_demo")

    counts, labels, patients = load_full_cohort()
    holdout = pilih_pasien_contoh(labels)
    train_ids = counts.index.difference(holdout, sort=False)
    X_train, y_train = counts.loc[train_ids], labels.loc[train_ids]
    log.info("Pasien contoh disisihkan: %s", holdout)
    log.info("Data latih: %d sampel; distribusi %s", len(X_train), y_train.value_counts().to_dict())

    pipe = build_pipeline(TAU, SMOTE_ON, MODEL)
    grid = build_param_grid(MODEL)
    search = GridSearchCV(
        pipe, grid, cv=_inner_cv(), scoring=config.PRIMARY_METRIC,
        n_jobs=config.SKLEARN_N_JOBS, refit=False,
    )
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        search.fit(X_train, y_train)
    search_s = time.perf_counter() - t0
    log.info("GridSearch selesai %.0f s; terbaik %s (F1 dalam %.4f)",
             search_s, search.best_params_, search.best_score_)

    t1 = time.perf_counter()
    best = clone(pipe).set_params(**search.best_params_)
    with warnings.catch_warnings(record=True) as refit_caught:
        warnings.simplefilter("always")
        best.fit(X_train, y_train)
    refit_s = time.perf_counter() - t1
    log.info("Refit pada %d sampel selesai %.0f s", len(X_train), refit_s)

    joblib.dump(best, OUT_DIR / "model_demo.joblib")

    import imblearn, pydeseq2, sklearn  # noqa: E401
    cv = search.cv_results_
    info = {
        "dibuat": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "konfigurasi": {"tau": TAU, "smote": SMOTE_ON, "model": MODEL},
        "code_version": CODE_VERSION,
        "n_latih": int(len(X_train)),
        "distribusi_latih": {k: int(v) for k, v in y_train.value_counts().items()},
        "pasien_contoh": [
            {"sample_barcode": s, "patient_barcode": str(patients.loc[s]), "label": str(labels.loc[s])}
            for s in holdout
        ],
        "hiperparameter_terpilih": search.best_params_,
        "f1_makro_validasi_dalam": float(search.best_score_),
        "kandidat": [
            {"params": p, "mean_test_score": float(m)}
            for p, m in zip(cv["params"], cv["mean_test_score"])
        ],
        "detik_pencarian": round(search_s, 1),
        "detik_refit": round(refit_s, 1),
        "peringatan_pencarian": sorted({f"{w.category.__name__}: {w.message}" for w in caught})[:20],
        "peringatan_refit": sorted({f"{w.category.__name__}: {w.message}" for w in refit_caught})[:20],
        "versi": {
            "python": platform.python_version(), "sklearn": sklearn.__version__,
            "imblearn": imblearn.__version__, "pydeseq2": pydeseq2.__version__,
        },
    }
    (OUT_DIR / "latih_model_demo.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False, default=str), encoding="utf-8",
    )
    log.info("Model dan ringkasan tersimpan di %s", OUT_DIR)


if __name__ == "__main__":
    main()

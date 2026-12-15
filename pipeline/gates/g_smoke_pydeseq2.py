"""G-smoke (PRD §6, Keras): `dds.deseq2()` berjalan tanpa galat pada satu
partisi NYATA, dengan versi paket terpasang sesungguhnya (R12 -- pandas di
luar matriks CI hulu PyDESeq2)."""
from __future__ import annotations

import logging
import sys

import pandas as pd
import pydeseq2
from pydeseq2.dds import DeseqDataSet
from pydeseq2.default_inference import DefaultInference

from pipeline.config import PYDESEQ2_N_CPUS, RESULTS_DIR
from pipeline.gates._common import record_gate_result
from pipeline.filtering import filter_genes_label_free
from pipeline.orchestrator import load_full_cohort

logger = logging.getLogger(__name__)


def main() -> int:
    logging.basicConfig(level=logging.INFO)
    counts, labels, _pb = load_full_cohort()

    # Satu partisi nyata kecil untuk asap -- 40 sampel pertama sudah cukup
    # untuk memicu jalur kode dds.deseq2() sesungguhnya.
    smoke_ids = labels.groupby(labels, sort=True).head(10).index
    subset = counts.loc[smoke_ids]
    y_subset = labels.loc[smoke_ids]
    subset = subset.loc[:, filter_genes_label_free(subset)]
    binary = y_subset.eq(y_subset.iloc[0]).map({True: "target", False: "other"})
    meta = pd.DataFrame({"condition": binary}, index=subset.index)

    details = {
        "pandas_version": pd.__version__,
        "pydeseq2_version": pydeseq2.__version__,
        "python_version": sys.version,
        "n_samples_smoke": subset.shape[0],
        "n_genes_smoke": subset.shape[1],
    }

    try:
        inference = DefaultInference(n_cpus=PYDESEQ2_N_CPUS)
        dds = DeseqDataSet(
            counts=subset.astype(int), metadata=meta, design="~condition",
            inference=inference, quiet=True,
        )
        dds.deseq2()
        passed = True
        details["requested_fit_type"] = str(dds.fit_type)
        details["effective_fit_type"] = str(dds.uns.get("disp_function_type", "unknown"))
    except Exception as exc:  # noqa: BLE001 -- gerbang mencatat kegagalan, bukan meloloskannya diam-diam
        passed = False
        details["error"] = f"{type(exc).__name__}: {exc}"
        logger.exception("G-smoke gagal")

    record_gate_result("G-smoke", passed, "Keras", details, RESULTS_DIR)
    print(f"[G-smoke] lulus={passed} | {details}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

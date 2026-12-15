"""G-cache-versi (PRD §6, Keras; mitigasi R11): mengubah `code_version`
harus membuat cache tingkat-1 MELESET dan menghitung ulang -- bukti bahwa
`Pipeline(memory=)`/`joblib.Memory` tidak diam-diam mengembalikan hasil
BASI setelah logika transformator/selektor berubah."""
from __future__ import annotations

import logging
from unittest.mock import patch

from pipeline.config import RESULTS_DIR
from pipeline.filtering import filter_genes_label_free
from pipeline.gates._common import isolated_gate_cache, record_gate_result
from pipeline.orchestrator import load_full_cohort

logger = logging.getLogger(__name__)


def main() -> int:
    logging.basicConfig(level=logging.INFO)
    counts, labels, _pb = load_full_cohort()
    selected = labels.groupby(labels, sort=True).head(30).index
    X, y = counts.loc[selected], labels.loc[selected]
    X = X.loc[:, filter_genes_label_free(X)]

    call_count = {"n": 0}
    with isolated_gate_cache(RESULTS_DIR) as cached:
        original_func = cached.func
        def counting_wrapper(*args, **kwargs):
            call_count["n"] += 1
            return original_func(*args, **kwargs)
        with patch.object(cached, "func", counting_wrapper):
            cached(X, y, "1.0")
            n_after_first = call_count["n"]
            cached(X, y, "1.0")
            n_after_repeat_same_version = call_count["n"]
            cached(X, y, "2.0")
            n_after_new_version = call_count["n"]
            cached(X, y, "2.0")
            n_after_repeat_new_version = call_count["n"]

    same_version_is_cache_hit = (n_after_repeat_same_version == n_after_first)
    new_version_is_cache_miss = (n_after_new_version == n_after_first + 1)
    new_version_repeat_is_cache_hit = (n_after_repeat_new_version == n_after_new_version)

    passed = same_version_is_cache_hit and new_version_is_cache_miss and new_version_repeat_is_cache_hit
    details = {
        "n_after_first_1.0": n_after_first,
        "n_after_repeat_1.0": n_after_repeat_same_version,
        "n_after_first_2.0": n_after_new_version,
        "n_after_repeat_2.0": n_after_repeat_new_version,
        "same_version_is_cache_hit": same_version_is_cache_hit,
        "new_version_is_cache_miss": new_version_is_cache_miss,
        "new_version_repeat_is_cache_hit": new_version_repeat_is_cache_hit,
    }
    record_gate_result("G-cache-versi", passed, "Keras", details, RESULTS_DIR)
    print(f"[G-cache-versi] lulus={passed} | {details}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

r"""Titik masuk Fase 9 (PRD §4.9, rencana implementasi Fase 9).

DoD: seluruh sembilan butir §4.9 dapat dihasilkan ULANG dari
`results/scores.parquet` SAJA (plus `results/confusion/*.json` untuk butir
8 dan `data/processed/sample_meta_final.parquet` untuk butir 9) -- tidak
menjalankan ulang eksperimen. Menjalankan skrip ini DUA KALI pada keluaran
Fase 8 yang sama harus menghasilkan `results/stats_report.json` IDENTIK
(seluruh permutasi/bootstrap memakai seed tetap)."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from pipeline.config import DATA_PROCESSED_DIR, PRIMARY_METRIC, RESULTS_DIR
from pipeline.schema import build_scores_parquet
from pipeline.stats import (
    bootstrap_ci_paired_diff, friedman_omnibus_by_factor,
    interaction_permutation_test, kendall_tau_rank_correlation_across_transforms,
    luminal_ab_confusion_analysis, nadeau_bengio_corrected_ttest,
    plate_subtype_association_test, posthoc_conover_holm,
)

logger = logging.getLogger(__name__)


def _aggregate_luminal_ab(results_dir: Path) -> dict:
    """Butir 8: agregasi seluruh `results/confusion/*.json` (setiap sel
    matriks) menjadi satu ringkasan lintas sel."""
    confusion_dir = results_dir / "confusion"
    total_errors = 0
    total_luma_lumb = 0
    n_cells = 0
    for path in sorted(confusion_dir.glob("*.json")):
        with open(path, "r", encoding="utf-8") as f:
            cm_data = json.load(f)
        analysis = luminal_ab_confusion_analysis(cm_data["matrix"], cm_data["classes"])
        total_errors += analysis["total_errors"]
        total_luma_lumb += analysis["luma_lumb_errors"]
        n_cells += 1
    frac = (total_luma_lumb / total_errors) if total_errors > 0 else float("nan")
    return {
        "n_cells_aggregated": n_cells, "total_errors": total_errors,
        "total_luma_lumb_errors": total_luma_lumb,
        "fraction_of_errors_luma_lumb": frac,
    }


def main(results_dir: Path | None = None) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if results_dir is None:
        results_dir = RESULTS_DIR

    df_long = build_scores_parquet(results_dir)
    report: dict = {"primary_metric": PRIMARY_METRIC}

    # 1-2. Omnibus Friedman + Kendall W per faktor
    report["friedman_omnibus"] = {}
    for factor in ["tau", "model", "smote"]:
        try:
            report["friedman_omnibus"][factor] = friedman_omnibus_by_factor(df_long, factor, PRIMARY_METRIC)
        except ValueError as exc:
            logger.warning("Friedman gagal untuk faktor=%s: %s", factor, exc)
            report["friedman_omnibus"][factor] = {"error": str(exc)}

    # 3. Uji lanjut -- HANYA faktor yang omnibusnya menolak H0
    report["posthoc_conover_holm"] = {}
    for factor, omnibus in report["friedman_omnibus"].items():
        if omnibus.get("reject_h0_alpha_0.05"):
            posthoc_df = posthoc_conover_holm(df_long, factor, PRIMARY_METRIC)
            report["posthoc_conover_holm"][factor] = posthoc_df.to_dict()

    # 4. Korelasi peringkat model antar transformasi
    rank_corr_df = kendall_tau_rank_correlation_across_transforms(df_long, PRIMARY_METRIC)
    report["kendall_tau_rank_correlation"] = rank_corr_df.to_dict(orient="records")

    # 5. Uji interaksi tau x model
    report["interaction_test"] = interaction_permutation_test(df_long, PRIMARY_METRIC, seed=42)

    # 6-7. CI bootstrap + Nadeau-Bengio untuk kontras utama: T1(vst) vs T4(raw),
    # rata-rata lintas model/smote/repeat, berpasangan per lipatan luar.
    wide = df_long[(df_long["metric"] == PRIMARY_METRIC) & (df_long["status"] == "selesai")]
    per_fold = wide.groupby(["repeat", "outer_fold", "tau"])["value"].mean().unstack("tau")
    if "vst" in per_fold.columns and "raw" in per_fold.columns:
        paired = per_fold[["vst", "raw"]].dropna()
        report["vst_vs_raw_bootstrap_ci"] = bootstrap_ci_paired_diff(
            paired["vst"].values, paired["raw"].values, seed=42,
        )
        diffs = (paired["vst"] - paired["raw"]).values
        n_test_avg = int(wide.groupby(["repeat", "outer_fold"])["value"].count().mean())  # kasar, dicatat sbg proksi
        report["vst_vs_raw_nadeau_bengio"] = nadeau_bengio_corrected_ttest(
            diffs, n_train=int(0.8 * 800), n_test=int(0.2 * 800),
        )

    # 8. Langit-langit Luminal A/B, diagregasi lintas seluruh sel
    confusion_dir = results_dir / "confusion"
    if confusion_dir.exists() and any(confusion_dir.glob("*.json")):
        report["luminal_ab_ceiling"] = _aggregate_luminal_ab(results_dir)
    else:
        report["luminal_ab_ceiling"] = {"error": "results/confusion/ kosong -- Fase 8 belum dijalankan"}

    # 9. Asosiasi subtipe x plat
    meta_path = DATA_PROCESSED_DIR / "sample_meta_final.parquet"
    if meta_path.exists():
        sample_meta = pd.read_parquet(meta_path)
        report["plate_subtype_association"] = plate_subtype_association_test(sample_meta)
    else:
        report["plate_subtype_association"] = {"error": f"{meta_path} tidak ada"}

    out_path = results_dir / "stats_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)
    logger.info("Laporan statistik ditulis: %s", out_path)
    return report


if __name__ == "__main__":
    main()

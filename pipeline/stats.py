r"""Rencana statistik (PRD §4.9, implementasi Bab 3 §3.9; rencana implementasi
Fase 9). Delapan butir, butir 4 dan 8 DIPULIHKAN pasca-audit (Fatal B-02,
Sedang-18 audit B) -- keduanya menjawab Rumusan Masalah 2 langsung, TIDAK
opsional.

Seluruh fungsi beroperasi pada `results/scores.parquet` (format PANJANG:
repeat, outer_fold, tau, smote, model, status, metric, value, ... -- lihat
`schema.build_scores_parquet`), bukan menjalankan ulang eksperimen."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

# ---------------------------------------------------------------------------
# Util bersama
# ---------------------------------------------------------------------------
_ALL_CELL_DIMS = ["repeat", "outer_fold", "tau", "smote", "model"]


def _wide_metric_table(df_long: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Filter ke satu metrik, hanya sel `"selesai"`, kembalikan format LEBAR
    (satu baris per sel, kolom = _ALL_CELL_DIMS + value)."""
    sub = df_long[(df_long["metric"] == metric) & (df_long["status"] == "selesai")]
    return sub[_ALL_CELL_DIMS + ["value"]].copy()


def _pivot_for_friedman(df_long: pd.DataFrame, factor: str, metric: str) -> tuple[np.ndarray, list]:
    """Blok = seluruh dimensi sel KECUALI `factor`; kolom = tingkat `factor`.
    Baris dengan nilai hilang pada SALAH SATU tingkat (blok tak lengkap)
    DIBUANG -- Friedman menuntut desain blok lengkap."""
    wide = _wide_metric_table(df_long, metric)
    block_cols = [c for c in _ALL_CELL_DIMS if c != factor]
    pivot = wide.pivot_table(index=block_cols, columns=factor, values="value")
    pivot = pivot.dropna(axis=0, how="any")
    levels = list(pivot.columns)
    return pivot.values, levels


# ---------------------------------------------------------------------------
# 1-2. Uji omnibus Friedman + ukuran efek Kendall W
# ---------------------------------------------------------------------------
def friedman_omnibus_by_factor(df_long: pd.DataFrame, factor: str, metric: str = "f1_macro") -> dict:
    """Uji Friedman satu faktor (transformasi/model/smote), blok = seluruh
    kombinasi dimensi sel lain. Ukuran efek Kendall W = chi2_F / (N(k-1))."""
    data, levels = _pivot_for_friedman(df_long, factor, metric)
    n_blocks, k_levels = data.shape
    if n_blocks == 0 or k_levels < 2:
        raise ValueError(
            f"Tidak cukup data untuk uji Friedman pada faktor={factor!r} "
            f"(n_blocks={n_blocks}, k_levels={k_levels})"
        )
    statistic, p_value = sp_stats.friedmanchisquare(*[data[:, i] for i in range(k_levels)])
    kendall_w = float(statistic / (n_blocks * (k_levels - 1))) if n_blocks * (k_levels - 1) > 0 else float("nan")
    return {
        "factor": factor, "metric": metric, "levels": levels,
        "n_blocks": int(n_blocks), "k_levels": int(k_levels),
        "statistic": float(statistic), "p_value": float(p_value),
        "kendall_w": kendall_w, "reject_h0_alpha_0.05": bool(p_value < 0.05),
    }


# ---------------------------------------------------------------------------
# 3. Uji lanjut Conover-Friedman, koreksi Holm -- HANYA bila omnibus menolak H0
# ---------------------------------------------------------------------------
def posthoc_conover_holm(df_long: pd.DataFrame, factor: str, metric: str = "f1_macro") -> pd.DataFrame:
    """PRD §4.9 butir 3: hanya bermakna dipanggil bila
    `friedman_omnibus_by_factor(...)["reject_h0_alpha_0.05"]` True untuk
    faktor ini -- pemanggil bertanggung jawab memeriksa itu (fungsi ini
    sendiri tidak menolak memanggil, agar dapat dipakai eksploratif)."""
    import scikit_posthocs as sp

    wide = _wide_metric_table(df_long, metric)
    block_cols = [c for c in _ALL_CELL_DIMS if c != factor]
    melted = wide.copy()
    melted["_block"] = melted[block_cols].astype(str).agg("|".join, axis=1)
    # scikit-posthocs menuntut block_id_col numerik eksplisit saat data
    # melted (setiap blok WAJAR muncul k_levels kali, sekali per tingkat
    # factor -- itulah sebabnya _block sendiri terduplikasi).
    melted["_block_id"] = melted["_block"].factorize()[0]
    return sp.posthoc_conover_friedman(
        melted, y_col="value", block_col="_block", block_id_col="_block_id",
        group_col=factor, p_adjust="holm", melted=True,
    )


# ---------------------------------------------------------------------------
# 4. (DIPULIHKAN, Fatal B-02) Korelasi peringkat model antar transformasi
# ---------------------------------------------------------------------------
def kendall_tau_rank_correlation_across_transforms(
    df_long: pd.DataFrame, metric: str = "f1_macro",
) -> pd.DataFrame:
    """Menjawab Rumusan Masalah 2 / Tujuan 2 langsung: apakah PERINGKAT model
    (macro-F1 rata-rata) bertahan lintas transformasi? Kendall tau_b antar
    setiap PASANGAN tau, dihitung dari rata-rata metrik per (tau, model)
    (rata-rata lintas repeat/outer_fold/smote)."""
    wide = _wide_metric_table(df_long, metric)
    per_tau_model = wide.groupby(["tau", "model"])["value"].mean().unstack("tau")
    taus = list(per_tau_model.columns)

    rows = []
    for i in range(len(taus)):
        for j in range(i + 1, len(taus)):
            t1, t2 = taus[i], taus[j]
            tau_b, p_value = sp_stats.kendalltau(per_tau_model[t1], per_tau_model[t2])
            rows.append({
                "tau_a": t1, "tau_b": t2, "kendall_tau_b": float(tau_b), "p_value": float(p_value),
                "n_models": int(per_tau_model.shape[0]),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5. (DIPULIHKAN) Uji interaksi transformasi x model, permutasi
# ---------------------------------------------------------------------------
def _interaction_statistic(table: np.ndarray) -> float:
    """Jumlah kuadrat residu interaksi (tabel dua-arah tanpa ulangan):
    residu = nilai - rerata_baris - rerata_kolom + rerata_total."""
    row_mean = table.mean(axis=1, keepdims=True)
    col_mean = table.mean(axis=0, keepdims=True)
    grand_mean = table.mean()
    residual = table - row_mean - col_mean + grand_mean
    return float(np.sum(residual ** 2))


def interaction_permutation_test(
    df_long: pd.DataFrame, metric: str = "f1_macro",
    n_resamples: int = 9999, seed: int = 42,
) -> dict:
    """Uji interaksi tau x model lewat permutasi (PRD §4.9 butir 5): scipy
    tidak punya Friedman dua-arah, dan `scipy.stats.permutation_test`
    bawaan tidak mendukung permutasi BERSTRATA (menggeser label tau HANYA
    di dalam blok model) secara native -- diimplementasikan manual dengan
    semantik yang persis sama (permutasi label tau independen per kolom
    model), didokumentasikan eksplisit karena ini penyimpangan dari
    pemanggilan literal fungsi scipy yang disebut PRD.

    Statistik: jumlah kuadrat residu interaksi pada tabel rerata (tau x
    model) -- nol bila efek tau aditif sempurna lintas model (tidak ada
    interaksi), besar bila peringkat/besaran efek tau berbeda antar model."""
    wide = _wide_metric_table(df_long, metric)
    pivot = wide.pivot_table(index="tau", columns="model", values="value", aggfunc="mean")
    pivot = pivot.dropna(axis=0, how="any").dropna(axis=1, how="any")
    taus, models = list(pivot.index), list(pivot.columns)
    observed_table = pivot.values
    observed_stat = _interaction_statistic(observed_table)

    # Blok mentah per (tau, model): rata-rata di atas MENGHILANGKAN variasi
    # antar blok (repeat/outer_fold/smote) yang justru dibutuhkan permutasi
    # -- permutasikan pada level SEL MENTAH, baru agregasi ke tabel tiap kali.
    raw = _wide_metric_table(df_long, metric)
    raw = raw[raw["tau"].isin(taus) & raw["model"].isin(models)]

    rng = np.random.default_rng(seed)
    null_stats = np.empty(n_resamples)
    for b in range(n_resamples):
        shuffled = raw.copy()
        # permutasi label tau INDEPENDEN di dalam setiap blok model (PRD:
        # "menggeser label tau dalam blok model").
        for model_name, idx in raw.groupby("model").groups.items():
            shuffled.loc[idx, "tau"] = rng.permutation(shuffled.loc[idx, "tau"].values)
        table_b = shuffled.pivot_table(index="tau", columns="model", values="value", aggfunc="mean")
        table_b = table_b.reindex(index=taus, columns=models)
        null_stats[b] = _interaction_statistic(table_b.values)

    p_value = float((1 + np.sum(null_stats >= observed_stat)) / (1 + n_resamples))
    return {
        "metric": metric, "observed_statistic": observed_stat,
        "p_value": p_value, "n_resamples": n_resamples,
        "taus": taus, "models": models,
    }


# ---------------------------------------------------------------------------
# 6. Selang kepercayaan bootstrap BCa, berpasangan
# ---------------------------------------------------------------------------
def bootstrap_ci_paired_diff(
    x: np.ndarray, y: np.ndarray, confidence_level: float = 0.95,
    n_resamples: int = 9999, seed: int = 42,
) -> dict:
    """Selang kepercayaan BCa untuk rerata selisih berpasangan (mis. dua
    konfigurasi tau/model pada blok repeat x outer_fold x smote yang sama).
    `x`, `y` HARUS berpasangan (indeks ke-i milik blok yang sama)."""
    x, y = np.asarray(x), np.asarray(y)
    if len(x) != len(y):
        raise ValueError(f"x dan y harus berpasangan (panjang sama): {len(x)} != {len(y)}")

    rng = np.random.default_rng(seed)
    res = sp_stats.bootstrap(
        (x, y), statistic=lambda a, b, axis=-1: np.mean(a - b, axis=axis),
        method="BCa", paired=True, confidence_level=confidence_level,
        n_resamples=n_resamples, random_state=rng,
    )
    return {
        "mean_diff": float(np.mean(x - y)),
        "ci_low": float(res.confidence_interval.low),
        "ci_high": float(res.confidence_interval.high),
        "confidence_level": confidence_level,
    }


# ---------------------------------------------------------------------------
# 7. Uji-t resampel terkoreksi Nadeau-Bengio
# ---------------------------------------------------------------------------
def nadeau_bengio_corrected_ttest(
    diffs: np.ndarray, n_train: int, n_test: int,
) -> dict:
    r"""Koreksi ragam untuk lipatan CV TAK BEBAS (E, `01_temuan_riset_kode.md`):
    var_terkoreksi = var(diffs, ddof=1) * (1/J + n_test/n_train), J = len(diffs).
    t = mean(diffs) / sqrt(var_terkoreksi); df = J - 1."""
    diffs = np.asarray(diffs, dtype=float)
    j = len(diffs)
    if j < 2:
        raise ValueError("Nadeau-Bengio menuntut >=2 selisih (lipatan)")

    mean_diff = float(np.mean(diffs))
    var_diff = float(np.var(diffs, ddof=1))
    corrected_var = var_diff * (1.0 / j + n_test / n_train)
    if corrected_var <= 0:
        t_stat = 0.0 if mean_diff == 0 else float("inf") * np.sign(mean_diff)
    else:
        t_stat = mean_diff / np.sqrt(corrected_var)
    df = j - 1
    p_value = float(2 * (1 - sp_stats.t.cdf(abs(t_stat), df=df))) if np.isfinite(t_stat) else 0.0
    return {
        "mean_diff": mean_diff, "corrected_variance": corrected_var,
        "t_statistic": float(t_stat), "df": df, "p_value": p_value,
        "n_folds": j, "n_train": n_train, "n_test": n_test,
    }


# ---------------------------------------------------------------------------
# 8. (DIPULIHKAN, Sedang-18 audit B) Analisis langit-langit Luminal A/B
# ---------------------------------------------------------------------------
def plate_subtype_association_test(sample_meta: pd.DataFrame) -> dict:
    """Butir ke-9 (rencana implementasi Fase 9, "Tambahan yang belum
    tercakup fase lain"): uji asosiasi subtipe PAM50 x identitas PLAT
    PENUH (hingga 24 tingkat) via chi-kuadrat independensi -- proksi
    panjang bacaan sudah teruji TIDAK berasosiasi (p=0,53) pada fase
    riset; di sini identitas plat SESUNGGUHNYA diuji (mitigasi R9
    pembauran batch).

    `sample_meta`: harus memuat kolom `pam50_4class` dan `plate`
    (`cohort.py` sudah menghasilkan `plate` lewat `_plate()`)."""
    table = pd.crosstab(sample_meta["pam50_4class"], sample_meta["plate"])
    chi2, p_value, dof, _expected = sp_stats.chi2_contingency(table)
    return {
        "chi2_statistic": float(chi2), "p_value": float(p_value), "dof": int(dof),
        "n_plates": int(table.shape[1]), "n_classes": int(table.shape[0]),
        "n_samples": int(table.values.sum()),
        "reject_h0_alpha_0.05": bool(p_value < 0.05),
    }


LUMINAL_PAIR = ("Luminal A", "Luminal B")
LABEL_REPRODUCIBILITY_CEILING = 0.90  # ~90% konkordansi antar-caller (F1, riset)


def luminal_ab_confusion_analysis(confusion_matrix: np.ndarray, classes: list[str]) -> dict:
    """Proporsi kesalahan klasifikasi yang merupakan pasangan Luminal A/B,
    dipisahkan dari pasangan kesalahan lain, dibandingkan terhadap langit-
    langit reproduksibilitas label ~90% (F1 `01_temuan_riset_kode.md`:
    konkordansi antar-caller PAM50 89,8-90,5% pada data proyek sendiri --
    kesalahan model pada pasangan INI tidak seharusnya ditafsirkan sebagai
    kegagalan model melebihi langit-langit itu)."""
    cm = np.asarray(confusion_matrix)
    n_classes = len(classes)
    if cm.shape != (n_classes, n_classes):
        raise ValueError(f"confusion_matrix {cm.shape} tidak cocok dengan {n_classes} kelas")

    total = int(cm.sum())
    total_correct = int(np.trace(cm))
    total_errors = total - total_correct

    idx = {c: i for i, c in enumerate(classes)}
    luma_lumb_errors = 0
    if LUMINAL_PAIR[0] in idx and LUMINAL_PAIR[1] in idx:
        a, b = idx[LUMINAL_PAIR[0]], idx[LUMINAL_PAIR[1]]
        luma_lumb_errors = int(cm[a, b] + cm[b, a])

    frac_of_errors = (luma_lumb_errors / total_errors) if total_errors > 0 else float("nan")
    # Taraf yang diharapkan SEMATA-MATA dari langit-langit reproduksibilitas
    # label (bukan kegagalan model): (1 - 0.90) dari observasi Luminal A/B.
    n_luma_lumb_observed = int(cm[idx[LUMINAL_PAIR[0]], :].sum() + cm[idx[LUMINAL_PAIR[1]], :].sum()) \
        if LUMINAL_PAIR[0] in idx and LUMINAL_PAIR[1] in idx else 0
    expected_from_label_noise = (1 - LABEL_REPRODUCIBILITY_CEILING) * n_luma_lumb_observed

    return {
        "total_errors": total_errors,
        "luma_lumb_errors": luma_lumb_errors,
        "fraction_of_errors_luma_lumb": frac_of_errors,
        "n_luma_lumb_observed": n_luma_lumb_observed,
        "expected_errors_from_label_noise_ceiling": expected_from_label_noise,
        "exceeds_label_noise_ceiling": bool(luma_lumb_errors > expected_from_label_noise),
        "label_reproducibility_ceiling": LABEL_REPRODUCIBILITY_CEILING,
    }

"""Menyiapkan data ringkas untuk halaman pameran interaktif.

Semua angka dibaca dari artefak yang sudah ada: matriks hitungan kohort,
label PAM50, prediksi lipatan luar run R=3, dan ringkasan panel. Tidak ada
pelatihan model baru.

Transformasi untuk visualisasi (histogram, rerata-SD, PCA, peta panas)
dipasang pada seluruh 800 pasien. Dalam eksperimen, parameter transformasi
dipasang hanya pada data latih; perbedaan ini dinyatakan di halaman.

Jalankan dari akar proyek:
    .venv/Scripts/python.exe demo/bangun_data.py
"""
from __future__ import annotations

import ast
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.config import PAM50_CLASSES  # noqa: E402
from pipeline.pam50_genes import (  # noqa: E402
    PAM50_PROLIFERATION_GENES,
    PAM50_SYMBOL_TO_ENSEMBL,
)
from pipeline.transforms import TRANSFORMS  # noqa: E402

RUN_ID = "3b1288132dc6759aa78a"
SNAP = ROOT / "snapshots" / RUN_ID
PANELS = ROOT / "hasil" / RUN_ID / "reports" / "panels.csv"
OUT = Path(__file__).resolve().parent / "data_pameran.json"

TAUS = ["vst", "log2_cpm", "median_ratio_log2", "raw"]
MODELS = ["svm", "rf", "knn", "mlp"]
SMOTES = ["S0", "S1"]
RENAMED = {"CDCA1": "NUF2", "KNTC2": "NDC80", "ORC6L": "ORC6"}
MARKERS = ["ESR1", "PGR", "FOXA1", "ERBB2", "GRB7", "KRT5", "KRT17", "FOXC1"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_snapshot_index() -> dict:
    gens = sorted((SNAP / "generations").iterdir())
    return json.loads((gens[-1] / "snapshot.json").read_text())["files"]


def read_blob(files: dict, key: str):
    return json.loads((SNAP / files[key]["blob"]).read_text())


def cell_key(r: int, f: int, tau: str, s: str, m: str, name: str) -> str:
    return f"cells/r{r:03d}/f{f:03d}/{tau}/{s}/{m}/attempt_0001/{name}"


def histogram(values: np.ndarray, lo: float, hi: float, bins: int) -> list[int]:
    clipped = np.clip(values, lo, hi)
    h, _ = np.histogram(clipped, bins=bins, range=(lo, hi))
    return h.astype(int).tolist()


def pca2(x: np.ndarray) -> tuple[np.ndarray, list[float]]:
    xc = x - x.mean(axis=0)
    u, s, _ = np.linalg.svd(xc, full_matrices=False)
    var = s**2 / (s**2).sum()
    return u[:, :2] * s[:2], [float(var[0]), float(var[1])]


def main() -> None:
    t0 = time.time()
    counts = pd.read_parquet(ROOT / "data/processed/counts_raw_n800.parquet")
    labels = pd.read_parquet(ROOT / "data/processed/labels_n800.parquet")["pam50_4class"]
    gene_meta = pd.read_parquet(ROOT / "data/processed/gene_meta_n800.parquet")
    labels = labels.loc[counts.index].astype(str)
    sym_by_id = dict(zip(gene_meta["gene_id"], gene_meta["gene_name"]))
    id_by_stem = {gid.split(".")[0]: gid for gid in gene_meta["gene_id"]}
    log(f"counts {counts.shape}")

    files = load_snapshot_index()

    # --- Corong gen per partisi luar (15 partisi; gen sama untuk semua model)
    funnel, sel_freq = [], {}
    for r in range(3):
        for f in range(5):
            g = read_blob(files, cell_key(r, f, "vst", "S0", "svm", "genes.json"))
            funnel.append([len(g["filtered_genes"]), len(g["selected_de_genes"]), len(g["selected_genes"])])
            for gid in g["selected_genes"]:
                sel_freq[gid] = sel_freq.get(gid, 0) + 1
    ref_genes = read_blob(files, cell_key(0, 0, "vst", "S0", "svm", "genes.json"))
    filtered = ref_genes["filtered_genes"]
    selected = ref_genes["selected_genes"]
    pam50_ids = {id_by_stem[e] for e in PAM50_SYMBOL_TO_ENSEMBL.values()}
    top_sel = sorted(sel_freq.items(), key=lambda kv: (-kv[1], sym_by_id[kv[0]]))
    always = [gid for gid, n in top_sel if n == 15]
    log(f"funnel ok; {len(always)} gen terpilih di 15/15 partisi")

    # --- Transformasi untuk visualisasi (dipasang pada seluruh kohort)
    xf = counts.loc[:, filtered]
    reps = {}
    for tau in TAUS:
        t = time.time()
        reps[tau] = TRANSFORMS[tau]().fit(xf).transform(xf)
        log(f"transformasi {tau} selesai ({time.time() - t:.0f} d)")

    # Histogram per pasien atas semua gen tersaring
    ranges = {}
    for tau in TAUS:
        v = reps[tau].to_numpy()
        hi = float(np.percentile(v, 99.0)) if tau == "raw" else float(np.ceil(v.max()))
        lo = 0.0 if tau == "raw" else float(np.floor(v.min()))
        ranges[tau] = [lo, hi]
    hist = {tau: [histogram(row, *ranges[tau], 40) for row in reps[tau].to_numpy()] for tau in TAUS}
    pstats = {
        tau: [
            [float(np.median(row)), float(row.max()), float((row > ranges[tau][1]).mean())]
            for row in reps[tau].to_numpy()
        ]
        for tau in TAUS
    }
    zero_share = (counts.to_numpy() == 0).mean(axis=1)
    lib_size = counts.sum(axis=1).astype(np.int64)

    # Rerata vs simpangan baku per gen (sampel 2.000 gen tetap)
    rng = np.random.default_rng(20261018)
    idx = rng.choice(len(filtered), size=2000, replace=False)
    meansd = {}
    for tau in TAUS:
        v = reps[tau].to_numpy()[:, idx]
        meansd[tau] = [[round(float(a), 3), round(float(b), 3)] for a, b in zip(v.mean(0), v.std(0, ddof=1))]

    # PCA pada 200 gen terpilih partisi pertama, distandardisasi per gen
    pca = {}
    for tau in TAUS:
        v = reps[tau].loc[:, selected].to_numpy()
        sd = v.std(0, ddof=1)
        sd[sd == 0] = 1.0
        z = (v - v.mean(0)) / sd
        coords, var = pca2(z)
        pca[tau] = {"xy": np.round(coords, 2).tolist(), "var": var}
    log("PCA selesai")

    # Peta panas 50 gen PAM50 (log2 CPM, skor-z per gen, dipotong +-3)
    lc = reps["log2_cpm"]
    pam_rows = []
    for sym, stem in PAM50_SYMBOL_TO_ENSEMBL.items():
        gid = id_by_stem[stem]
        if gid not in lc.columns:
            raise ValueError(f"Gen PAM50 {sym} tidak lolos penyaringan")
        pam_rows.append((RENAMED.get(sym, sym), gid, sym in PAM50_PROLIFERATION_GENES))
    zpam = pd.DataFrame(
        {sym: (lc[gid] - lc[gid].mean()) / lc[gid].std(ddof=1) for sym, gid, _ in pam_rows},
        index=lc.index,
    ).clip(-3, 3)
    class_mean = zpam.groupby(labels).mean()
    gene_order = sorted(
        zpam.columns,
        key=lambda g: (PAM50_CLASSES.index(class_mean[g].idxmax()), -class_mean[g].max()),
    )
    patient_order = []
    for cls in PAM50_CLASSES:
        members = labels.index[labels == cls]
        score = zpam.loc[members, gene_order[:10]].mean(axis=1)
        patient_order += list(score.sort_values(ascending=False).index)
    pos = {sid: i for i, sid in enumerate(counts.index)}
    heat = (zpam.loc[patient_order, gene_order].to_numpy() * 10).round().astype(int)
    prolif_syms = {RENAMED.get(s, s) for s in PAM50_PROLIFERATION_GENES}

    # Penanda untuk permainan tebak subtipe: persentil dalam kohort
    marker_vals = {}
    for sym in MARKERS:
        stem = PAM50_SYMBOL_TO_ENSEMBL.get(sym)
        gid = id_by_stem[stem] if stem else next(g for g, s in sym_by_id.items() if s == sym)
        marker_vals[sym] = lc[gid]
    prolif = zpam[[s for s in zpam.columns if s in prolif_syms]].mean(axis=1)
    marker_raw = {sym: counts[marker_vals[sym].name].astype(int).tolist() for sym in MARKERS}
    marker_vals["Proliferasi"] = prolif
    marker_pct = {
        k: np.round(v.rank(pct=True).loc[counts.index] * 100).astype(int).tolist()
        for k, v in marker_vals.items()
    }

    # --- Prediksi lipatan luar pengulangan pertama (r000), 32 konfigurasi
    configs = [(m, tau, s) for s in SMOTES for tau in TAUS for m in MODELS]
    probs = np.zeros((len(counts), len(configs), 4), dtype=int)
    fold_of = np.full(len(counts), -1, dtype=int)
    for ci, (m, tau, s) in enumerate(configs):
        seen = 0
        for f in range(5):
            p = read_blob(files, cell_key(0, f, tau, s, m, "predictions.json"))
            for row in p["rows"]:
                i = pos[row["sample_id"]]
                probs[i, ci] = [round(row["probabilities"][c] * 1000) for c in PAM50_CLASSES]
                if row["y_true"] != labels.iloc[i]:
                    raise ValueError(f"Label tidak cocok untuk {row['sample_id']}")
                fold_of[i] = f
                seen += 1
        if seen != len(counts):
            raise ValueError(f"{m}-{tau}-{s}: {seen} prediksi, bukan {len(counts)}")
    log("prediksi r000 terbaca untuk 32 konfigurasi")

    # --- Ringkasan panel (sumber angka Bab IV)
    panels = pd.read_csv(PANELS)
    results = []
    for _, row in panels.iterrows():
        cm = np.array(ast.literal_eval(row["pooled_confusion"]))
        results.append({
            "model": row["model"], "tau": row["tau"], "smote": "S1" if row["smote"] else "S0",
            "mean": round(float(row["macro_f1_mean"]), 5), "sd": round(float(row["macro_f1_sd"]), 5),
            "class_f1": {k: round(v, 4) for k, v in ast.literal_eval(row["class_f1_pooled"]).items()},
            "confusion": cm.tolist(),
        })
    if len(results) != 32:
        raise ValueError("panels.csv tidak berisi 32 konfigurasi")

    # Cek silang: matriks kebingungan gabungan dari prediksi = panels.csv
    for res in results:
        cm = np.zeros((4, 4), dtype=int)
        for r in range(3):
            for f in range(5):
                p = read_blob(files, cell_key(r, f, res["tau"], res["smote"], res["model"], "predictions.json"))
                for row in p["rows"]:
                    cm[PAM50_CLASSES.index(row["y_true"]), PAM50_CLASSES.index(row["y_pred"])] += 1
        if cm.tolist() != res["confusion"]:
            raise ValueError(f"Kebingungan tidak cocok untuk {res}")
    log("cek silang kebingungan: cocok untuk 32 konfigurasi")

    data = {
        "run_id": RUN_ID,
        "classes": PAM50_CLASSES,
        "taus": TAUS, "models": MODELS, "smotes": SMOTES,
        "configs": [list(c) for c in configs],
        "n_genes_total": int(counts.shape[1]),
        "funnel": funnel,
        "always_selected": [sym_by_id[g] for g in always],
        "always_selected_pam50": [sym_by_id[g] for g in always if g in pam50_ids],
        "top_selected": [[sym_by_id[g], n, g in pam50_ids] for g, n in top_sel[:30]],
        "patients": [
            {
                "id": sid, "label": labels.iloc[i], "fold": int(fold_of[i]),
                "zero": round(float(zero_share[i]), 4), "lib": int(lib_size.iloc[i]),
            }
            for i, sid in enumerate(counts.index)
        ],
        "n_filtered_ref": len(filtered),
        "marker_raw": marker_raw,
        "hist_ranges": ranges,
        "hist": hist,
        "pstats": {t: [[round(a, 2), round(b, 2), round(c, 4)] for a, b, c in v] for t, v in pstats.items()},
        "meansd": meansd,
        "pca": pca,
        "heat": {
            "genes": gene_order,
            "prolif": [g in prolif_syms for g in gene_order],
            "patients": [pos[s] for s in patient_order],
            "values": heat.tolist(),
        },
        "markers": marker_pct,
        "probs": probs.tolist(),
        "results": results,
    }
    OUT.write_text(json.dumps(data, separators=(",", ":")))
    log(f"tulis {OUT.name}: {OUT.stat().st_size / 1e6:.2f} MB, total {time.time() - t0:.0f} d")


if __name__ == "__main__":
    main()

"""Ekspor model demo ke JSON agar inferensinya berjalan di browser tanpa Python.

Masukan: `model/model_demo.joblib` dan `model/latih_model_demo.json` dari
`latih_model_demo.py`. Keluaran:

- `aplikasi/data/model_demo.json`: parameter model (median-of-ratios, VST,
  200 gen, standardisasi, SVM RBF, kalibrasi sigmoid), peta PCA data latih,
  gen penanda, rentang QC, sidik jari sampel latih, dan kinerja skripsi.
- `aplikasi/data/contoh_sampel.json`: 14 sampel contoh yang tidak pernah
  dilihat model (12 pasien tersisih + 2 sampel di luar cakupan empat kelas).
- `model/verifikasi_inferensi.json`: keluaran Python untuk diuji ulang oleh
  `uji_inferensi.cjs` (JavaScript harus menghasilkan angka yang sama).
- `contoh_berkas/*.tsv`: salinan berkas GDC asli ke-14 sampel contoh, untuk
  peragaan unggah berkas.

Sebelum menulis apa pun, skrip menghitung ulang probabilitas dengan numpy
dari parameter yang sudah dibulatkan dan membandingkannya dengan
`predict_proba` scikit-learn untuk 802 sampel. Bila kelas terprediksi
berbeda untuk satu sampel saja, skrip berhenti.

    .venv/Scripts/python.exe demo/ekspor_model_demo.py
"""
from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline import config  # noqa: E402
from pipeline.io_raw import TCGA_BRCA_DIR, read_one_tsv  # noqa: E402
from pipeline.orchestrator import load_full_cohort  # noqa: E402
from pipeline.pam50_genes import PAM50_SYMBOL_TO_ENSEMBL  # noqa: E402

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "model"
DATA_DIR = HERE / "aplikasi" / "data"
BERKAS_DIR = HERE / "contoh_berkas"
ANALISIS = ROOT / "hasil"
N_KOMPONEN = 10
NAMA_TAU = {"vst": "VST", "log2_cpm": "log2-CPM", "median_ratio_log2": "median-of-ratios + log2", "raw": "hitungan mentah"}

# Gen penanda biologis untuk panel penjelas. Perannya mengikuti Bab II
# (Parker dkk. 2009). Panel ini tidak dipakai model untuk memutuskan kelas.
PENANDA = [
    ("ESR1", "Reseptor estrogen", "Luminal"),
    ("PGR", "Reseptor progesteron", "Luminal"),
    ("FOXA1", "Penanda luminal", "Luminal"),
    ("ERBB2", "Gen HER2", "HER2"),
    ("GRB7", "Amplikon HER2", "HER2"),
    ("MKI67", "Proliferasi (Ki-67)", "Proliferasi"),
    ("CCNB1", "Siklus sel", "Proliferasi"),
    ("KRT5", "Keratin basal", "Basal"),
    ("FOXC1", "Penanda basal", "Basal"),
]


def bulat(values, sig: int) -> list[float]:
    return [float(f"{v:.{sig}g}") for v in np.asarray(values, dtype=float).ravel()]


def fnv1a(text: str) -> str:
    h = 0x811C9DC5
    for b in text.encode("ascii"):
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
    return f"{h:08x}"


def sidik_jari(counts_200: np.ndarray) -> str:
    return fnv1a(",".join(str(int(c)) for c in counts_200))


def baca_statistik_n(fp: Path) -> dict[str, int]:
    """Empat baris ringkasan STAR (N_*) pada kolom unstranded."""
    with open(fp, encoding="utf-8") as f:
        f.readline()
        header = f.readline().rstrip("\n").split("\t")
        iu = header.index("unstranded")
        out = {}
        for _ in range(4):
            parts = f.readline().rstrip("\n").split("\t")
            out[parts[0]] = int(parts[iu])
    return out


# ---------------------------------------------------------------------------
# Inferensi rujukan dengan numpy dari parameter terekspor. Logikanya sama
# baris demi baris dengan aplikasi/inferensi.js.
# ---------------------------------------------------------------------------
def vst_fn(normed: np.ndarray, P: dict) -> np.ndarray:
    v = P["vst"]
    if v["tipe"] == "parametric":
        a0, a1 = v["a0"], v["a1"]
        return np.log2((1 + a1 + 2 * a0 * normed
                        + 2 * np.sqrt(a0 * normed * (1 + a1 + a0 * normed))) / (4 * a0))
    md = v["mean_disp"]
    return (2 * np.arcsinh(np.sqrt(md * normed)) - np.log(md) - np.log(4)) / np.log(2)


def faktor_ukuran(ref_counts: np.ndarray, logmeans: np.ndarray) -> float:
    with np.errstate(divide="ignore"):
        lr = np.log(ref_counts.astype(float)) - logmeans
    return float(np.exp(np.median(lr)))


def inferensi_manual(ref_counts, feat_counts, P, arr) -> dict:
    sf = faktor_ukuran(ref_counts, arr["logmeans"])
    vst = vst_fn(feat_counts.astype(float) / sf, P)
    z = (vst - arr["mean"]) / arr["scale"]
    k = np.exp(-P["svm"]["gamma"] * ((arr["sv"] - z) ** 2).sum(axis=1))
    n_sup = P["svm"]["n_support"]
    start = np.concatenate([[0], np.cumsum(n_sup)[:-1]])
    dual, icpt = arr["dual"], P["svm"]["intercept"]
    n = len(n_sup)
    ovo, p = [], 0
    for i in range(n):
        for j in range(i + 1, n):
            si, sj = start[i], start[j]
            s = (dual[j - 1, si:si + n_sup[i]] * k[si:si + n_sup[i]]).sum()
            s += (dual[i, sj:sj + n_sup[j]] * k[sj:sj + n_sup[j]]).sum()
            ovo.append(s + icpt[p])
            p += 1
    votes, conf, p = np.zeros(n), np.zeros(n), 0
    for i in range(n):
        for j in range(i + 1, n):
            conf[i] += ovo[p]
            conf[j] -= ovo[p]
            if ovo[p] < 0:
                votes[j] += 1
            else:
                votes[i] += 1
            p += 1
    ovr = votes + conf / (3 * (np.abs(conf) + 1))
    a, b = np.array(P["kalibrasi"]["a"]), np.array(P["kalibrasi"]["b"])
    raw = 1 / (1 + np.exp(a * ovr + b))
    proba = raw / raw.sum() if raw.sum() != 0 else np.full(n, 1 / n)
    return {"sf": sf, "z": z, "ovr": ovr, "proba": proba}


def main() -> None:
    info = json.loads((MODEL_DIR / "latih_model_demo.json").read_text(encoding="utf-8"))
    model = joblib.load(MODEL_DIR / "model_demo.joblib")
    counts, labels, patients = load_full_cohort()
    gene_meta = pd.read_parquet(config.DATA_PROCESSED_DIR / "gene_meta_n800.parquet").set_index("gene_id")
    sample_meta = pd.read_parquet(config.DATA_PROCESSED_DIR / "sample_meta_final.parquet").set_index("sample_barcode")

    holdout = [p["sample_barcode"] for p in info["pasien_contoh"]]
    train_ids = counts.index.difference(holdout, sort=False)
    assert len(train_ids) == info["n_latih"]

    # --- komponen pipeline -------------------------------------------------
    fs = model.named_steps["features"]
    vst_t = fs.tau_transform_
    dds = vst_t.dds_
    scaler = model.named_steps["scaler"]
    cal = model.named_steps["model"]
    assert len(cal.calibrated_classifiers_) == 1, "ensemble=False harus menghasilkan satu pengklasifikasi"
    cc = cal.calibrated_classifiers_[0]
    svc = cc.estimator
    classes = [str(c) for c in cal.classes_]
    assert list(svc.classes_) == classes
    assert svc.decision_function_shape == "ovr" and svc.kernel == "rbf"

    train_genes = np.asarray(vst_t.train_genes_)
    ref_mask = np.asarray(dds.filtered_genes, dtype=bool)
    ref_ids = train_genes[ref_mask].tolist()
    logmeans = np.asarray(dds.logmeans, dtype=float)[ref_mask]
    feat_ids = list(fs.selected_genes_)
    sym = gene_meta["gene_name"]
    pam50_unversioned = set(PAM50_SYMBOL_TO_ENSEMBL.values())
    pam50_ids = {gid for gid in gene_meta.index if gid.split(".")[0] in pam50_unversioned}

    if dds.vst_fit_type == "parametric":
        a0, a1 = (float(x) for x in dds.uns["vst_trend_coeffs"])
        vst_param = {"tipe": "parametric", "a0": float(f"{a0:.15g}"), "a1": float(f"{a1:.15g}")}
    else:
        raise SystemExit(f"vst_fit_type {dds.vst_fit_type!r} belum didukung ekspor ini")

    P = {
        "kelas": classes,
        "ref": {"gene_ids": ref_ids, "logmeans": bulat(logmeans, 12)},
        "vst": vst_param,
        "fitur": {
            "gene_ids": feat_ids,
            "simbol": [str(sym.get(g, g)) for g in feat_ids],
            "pam50": [g in pam50_ids for g in feat_ids],
            "mean": bulat(scaler.mean_, 12),
            "scale": bulat(scaler.scale_, 12),
        },
        "svm": {
            "gamma": float(f"{svc._gamma:.15g}"),
            "C": float(svc.C),
            "n_support": [int(x) for x in svc.n_support_],
            "intercept": bulat(svc.intercept_, 15),
            "sv": [bulat(row, 7) for row in svc.support_vectors_],
            "dual_coef": [bulat(row, 9) for row in svc.dual_coef_],
        },
        "kalibrasi": {
            "a": [float(f"{c.a_:.15g}") for c in cc.calibrators],
            "b": [float(f"{c.b_:.15g}") for c in cc.calibrators],
        },
    }
    arr = {
        "logmeans": np.array(P["ref"]["logmeans"]),
        "mean": np.array(P["fitur"]["mean"]), "scale": np.array(P["fitur"]["scale"]),
        "sv": np.array(P["svm"]["sv"]), "dual": np.array(P["svm"]["dual_coef"]),
    }

    # --- sampel di luar cakupan (bukan anggota kohort 800) -------------------
    lab_raw = pd.read_csv(TCGA_BRCA_DIR / "pam50_labels.csv")
    gdc = pd.read_csv(TCGA_BRCA_DIR / "gdc_file_metadata.tsv", sep="\t").rename(columns={
        "analysis.input_files.0.proportion_reads_mapped": "mapped",
        "cases.0.samples.0.preservation_method": "preservation",
    })[["file_id", "mapped", "preservation"]]
    luar = lab_raw[~lab_raw["file_id"].isin(sample_meta["file_id"])].merge(gdc, on="file_id", how="left")
    luar = luar[(luar["mapped"] >= config.MAPPED_READS_THRESHOLD) & (luar["preservation"] != "FFPE")
                & ~luar["patient_barcode"].isin(patients.values)]
    rng = np.random.default_rng(config.MASTER_SEED)
    pilih_luar = []
    for kondisi, kategori in [(luar["pam50_call_rnaseq"] == "Normal", "normal_like"),
                              (luar["pam50_call_rnaseq"].isna(), "tanpa_label")]:
        pool = luar[kondisi].sort_values("sample_barcode")
        row = pool.iloc[int(rng.integers(len(pool)))]
        pilih_luar.append((row, kategori))

    luar_counts = {}
    for row, _ in pilih_luar:
        df = read_one_tsv(row["file_id"], row["file_name"]).set_index("gene_id")["unstranded"]
        luar_counts[row["sample_barcode"]] = df.reindex(counts.columns).astype(np.int64)
    X_luar = pd.DataFrame(luar_counts).T[counts.columns]

    # --- verifikasi: numpy dari parameter terekspor vs scikit-learn ---------
    X_all = pd.concat([counts, X_luar])
    proba_sk = model.predict_proba(X_all)
    assert list(model.classes_) == classes
    ref_idx = X_all.columns.get_indexer(ref_ids)
    feat_idx = X_all.columns.get_indexer(feat_ids)
    assert (ref_idx >= 0).all() and (feat_idx >= 0).all()
    values = X_all.to_numpy()
    manual = [inferensi_manual(values[i, ref_idx], values[i, feat_idx], P, arr) for i in range(len(X_all))]
    proba_np = np.array([m["proba"] for m in manual])
    max_diff = float(np.abs(proba_np - proba_sk).max())
    same_pred = bool((proba_np.argmax(1) == proba_sk.argmax(1)).all())
    print(f"Selisih probabilitas maksimum numpy vs sklearn: {max_diff:.2e}; kelas sama: {same_pred}")
    if not same_pred or max_diff > 1e-4:
        raise SystemExit("Parameter terekspor tidak mereproduksi model scikit-learn")

    # --- PCA ruang model pada data latih --------------------------------------
    pos = {s: i for i, s in enumerate(X_all.index)}
    tr = np.array([pos[s] for s in train_ids])
    Z = np.array([m["z"] for m in manual])
    Zt = Z[tr]
    mu = Zt.mean(axis=0)
    _, S, Vt = np.linalg.svd(Zt - mu, full_matrices=False)
    comps = Vt[:N_KOMPONEN]
    eig = (S[:N_KOMPONEN] ** 2) / (len(Zt) - 1)
    var_total = float(((Zt - mu) ** 2).sum() / (len(Zt) - 1))

    def skor_pca(z):
        c = (z - mu) @ comps.T
        t2 = float((c ** 2 / eig).sum())
        q = float((((z - mu) - c @ comps) ** 2).sum())
        return c, t2, q

    pca_tr = [skor_pca(z) for z in Zt]
    t2_tr = np.array([x[1] for x in pca_tr])
    q_tr = np.array([x[2] for x in pca_tr])
    kelas_idx = {c: i for i, c in enumerate(classes)}
    P["pca"] = {
        "mean": bulat(mu, 9),
        "komponen": [bulat(r, 9) for r in comps],
        "eigen": bulat(eig, 12),
        "proporsi_varians": bulat(eig / var_total, 4),
        "t2_p99": float(f"{np.percentile(t2_tr, 99):.6g}"),
        "q_p99": float(f"{np.percentile(q_tr, 99):.6g}"),
        "latih": {
            "x": [round(float(x[0][0]), 3) for x in pca_tr],
            "y": [round(float(x[0][1]), 3) for x in pca_tr],
            "k": [kelas_idx[labels.loc[s]] for s in train_ids],
        },
    }

    # --- gen penanda: sebaran VST per kelas pada data latih --------------------
    sf_all = np.array([m["sf"] for m in manual])
    sym_to_id = {}
    for gid, s in sym.items():
        if s in {p[0] for p in PENANDA} and not gid.endswith("_PAR_Y"):
            sym_to_id.setdefault(s, gid)
    penanda = []
    for s, peran, kelompok in PENANDA:
        gid = sym_to_id[s]
        vals = vst_fn(values[tr, X_all.columns.get_loc(gid)] / sf_all[tr], P)
        lab_tr = labels.loc[train_ids].to_numpy()
        penanda.append({
            "simbol": s, "gene_id": gid, "peran": peran, "kelompok": kelompok,
            "di_model": gid in feat_ids,
            "median_kelas": [round(float(np.median(vals[lab_tr == c])), 3) for c in classes],
            "p5": round(float(np.percentile(vals, 5)), 3),
            "p95": round(float(np.percentile(vals, 95)), 3),
            "min": round(float(vals.min()), 3), "max": round(float(vals.max()), 3),
        })
    P["penanda"] = penanda

    # --- rentang QC dari data latih ---------------------------------------------
    lib_all = values.sum(axis=1)
    ref_nonzero = (values[:, ref_idx] > 0).mean(axis=1)
    frac_terhitung = []
    for s in train_ids:
        r = sample_meta.loc[s]
        n = baca_statistik_n(TCGA_BRCA_DIR / r["file_id"] / r["file_name"])
        frac_terhitung.append(lib_all[pos[s]] / (lib_all[pos[s]] + sum(n.values())))
    frac_terhitung = np.array(frac_terhitung)

    def rentang(v):
        v = np.asarray(v, dtype=float)
        return {k: float(f"{x:.6g}") for k, x in
                zip(["min", "p1", "p50", "p99", "max"], np.percentile(v, [0, 1, 50, 99, 100]))}

    P["qc"] = {
        "ukuran_pustaka": rentang(lib_all[tr]),
        "faktor_ukuran": rentang(sf_all[tr]),
        "proporsi_terhitung": rentang(frac_terhitung),
        "ref_nonzero": rentang(ref_nonzero[tr]),
        "n_gen_berkas": int(counts.shape[1]),
        "gene_model": "GENCODE v36",
    }

    # --- sidik jari ------------------------------------------------------------
    sj = [sidik_jari(values[i, feat_idx]) for i in range(len(X_all))]
    sj_latih = sorted({sj[pos[s]] for s in train_ids})
    assert len(sj_latih) == len(train_ids), "sidik jari bertabrakan"
    P["sidik_jari_latih"] = sj_latih

    # --- kinerja dari validasi silang bersarang skripsi ---------------------------
    conf = pd.read_csv(ANALISIS / "configurations.csv")
    conf["rank"] = conf["f1_macro_mean"].rank(ascending=False, method="min").astype(int)
    row = conf[(conf.tau == "vst") & (conf.smote) & (conf.model == "svm")].iloc[0]
    second = conf.sort_values("f1_macro_mean", ascending=False).iloc[1]
    cm = pd.read_csv(ANALISIS / "class_metrics.csv")
    cm = cm[(cm.tau == "vst") & (cm.smote) & (cm.model == "svm")].set_index("class")
    P["kinerja"] = {
        "peringkat": int(row["rank"]), "n_konfigurasi": int(len(conf)), "n_evaluasi": int(row["n"]),
        "akurasi": [round(float(row.accuracy_mean), 4), round(float(row.accuracy_sd), 4)],
        "f1_makro": [round(float(row.f1_macro_mean), 4), round(float(row.f1_macro_sd), 4)],
        "auc": [round(float(row.roc_auc_ovr_macro_mean), 4), round(float(row.roc_auc_ovr_macro_sd), 4)],
        "f1_kedua": round(float(second.f1_macro_mean), 4),
        "kedua": f"{NAMA_TAU[second.tau]}, {'SMOTE' if second.smote else 'tanpa SMOTE'}, {second.model.upper()}",
        "per_kelas": {c: {"recall": round(float(cm.loc[c, "recall_pooled"]), 4),
                          "presisi": round(float(cm.loc[c, "precision_pooled"]), 4),
                          "n": int(cm.loc[c, "support_appearances"])} for c in classes},
    }
    P["meta"] = {
        "dibuat": datetime.fromisoformat(info["dibuat"]).astimezone().isoformat(timespec="minutes"),
        "n_latih": info["n_latih"],
        "distribusi_latih": info["distribusi_latih"],
        "hiperparameter": info["hiperparameter_terpilih"],
        "f1_validasi_dalam": round(info["f1_makro_validasi_dalam"], 4),
        "versi": info["versi"], "code_version": info["code_version"],
        "n_gen_filter": len(fs.filtered_genes_), "n_gen_de": len(fs.selected_de_genes_),
        "n_ref": len(ref_ids), "n_sv": int(sum(P["svm"]["n_support"])),
        "n_pam50_di_model": int(sum(P["fitur"]["pam50"])),
        "selisih_maks_vs_sklearn": max_diff,
    }

    # --- contoh sampel ----------------------------------------------------------
    gen_contoh = list(dict.fromkeys(ref_ids + feat_ids + [p["gene_id"] for p in penanda]))
    g_idx = X_all.columns.get_indexer(gen_contoh)
    BERKAS_DIR.mkdir(exist_ok=True)
    contoh, verif = [], []
    entri = [(s, "berlabel", str(labels.loc[s]), sample_meta.loc[s]) for s in holdout]
    entri += [(r["sample_barcode"], kat,
               "Normal-like" if kat == "normal_like" else None, r) for r, kat in pilih_luar]
    for no, (s, kat, lab, r) in enumerate(entri, start=1):
        i = pos[s]
        fp = TCGA_BRCA_DIR / r["file_id"] / r["file_name"]
        n = baca_statistik_n(fp)
        nama_berkas = f"{no:02d}_{s}.rna_seq.augmented_star_gene_counts.tsv"
        shutil.copyfile(fp, BERKAS_DIR / nama_berkas)
        contoh.append({
            "no": no, "barcode": s, "pasien": s[:12], "kategori": kat, "label": lab,
            "berkas": nama_berkas, "file_id": r["file_id"],
            "ukuran_pustaka": int(lib_all[i]), "statistik_n": n,
            "hitungan": [int(x) for x in values[i, g_idx]],
            "sidik_jari": sj[i],
        })
        verif.append({"barcode": s, "proba": proba_sk[i].tolist(), "proba_np": manual[i]["proba"].tolist(),
                      "sf": manual[i]["sf"], "ovr": manual[i]["ovr"].tolist(), "sidik_jari": sj[i],
                      "berkas": nama_berkas})
    rng2 = np.random.default_rng(7)
    for i in sorted(rng2.choice(tr, size=40, replace=False)):
        verif.append({"barcode": X_all.index[i], "proba": proba_sk[i].tolist(),
                      "proba_np": manual[i]["proba"].tolist(), "sf": manual[i]["sf"],
                      "ovr": manual[i]["ovr"].tolist(), "sidik_jari": sj[i],
                      "hitungan": [int(x) for x in values[i, g_idx]], "ukuran_pustaka": int(lib_all[i])})

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "model_demo.json").write_text(json.dumps(P, separators=(",", ":")), encoding="utf-8")
    (DATA_DIR / "contoh_sampel.json").write_text(
        json.dumps({"gen": gen_contoh, "sampel": contoh}, separators=(",", ":")), encoding="utf-8")
    (MODEL_DIR / "verifikasi_inferensi.json").write_text(
        json.dumps({"gen": gen_contoh, "kasus": verif}, separators=(",", ":")), encoding="utf-8")

    for c, v in zip(contoh, verif):
        k = classes[int(np.argmax(v["proba"]))]
        print(f"{c['no']:02d} {c['barcode']} label={c['label']!s:14} prediksi={k:14} p={max(v['proba']):.3f}")
    print("Ukuran model_demo.json:", (DATA_DIR / "model_demo.json").stat().st_size // 1024, "KB;",
          "contoh_sampel.json:", (DATA_DIR / "contoh_sampel.json").stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()

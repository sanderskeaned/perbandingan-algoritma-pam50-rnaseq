"""K1 diagnostic: does SVM on raw counts (T4) improve on the OUTER test folds when the gamma grid
is extended below 0.001?  Rebuilds the 30 SVM-raw cells from recorded partitions and recorded
gene lists (no DE/RFE rerun), first reproducing the recorded scores with the original grid.

Usage: uv run python hasil/pemeriksaan_gamma/k1_gamma_outer.py <project_root> <output.json>
Needs data/processed/ (see README.md) and snapshots/ from the evidence package.
Diagnostic only.
"""
import sys, json, hashlib, time, warnings
from pathlib import Path
import numpy as np, pandas as pd, sklearn, imblearn
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import f1_score
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

ROOT = Path(sys.argv[1]); RUN = "3b1288132dc6759aa78a"; SNAP = ROOT / "snapshots" / RUN
print("sklearn", sklearn.__version__, "imblearn", imblearn.__version__, "numpy", np.__version__, flush=True)
rows = [json.loads(l) for l in open(ROOT / "hasil" / RUN / "scores.jsonl", encoding="utf-8")]
idx = json.loads(sorted((SNAP / "generations").glob("generation_*/snapshot.json"))[-1].read_bytes())["files"]

def blob(p):
    rec = idx[p]; raw = (SNAP / rec["blob"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == rec["sha256"]; return json.loads(raw)

cell = {(r["model"], r["tau"], r["smote"], r["repeat"], r["outer_fold"]): r for r in rows}
counts = pd.read_parquet(ROOT / "data/processed/counts_raw_n800.parquet")
labels = pd.read_parquet(ROOT / "data/processed/labels_n800.parquet")["pam50_4class"].reindex(counts.index)
print("counts", counts.shape, flush=True)


class RecordedGenes(BaseEstimator, TransformerMixin):
    """Stands in for FeatureSpaceBuilder(tau='raw'): returns the recorded 200 genes of the partition
    whose training samples are exactly the ones passed to fit()."""
    def __init__(self, table=None):
        self.table = table
    def fit(self, X, y=None):
        self.genes_ = self.table[hashlib.sha1("|".join(map(str, X.index)).encode()).hexdigest()]
        return self
    def transform(self, X):
        return X.loc[:, self.genes_].astype(float)


def pipe(smote, table):
    steps = [("features", RecordedGenes(table)), ("scaler", StandardScaler())]
    if smote:
        steps.append(("smote", SMOTE(k_neighbors=5, random_state=42)))
    steps.append(("model", CalibratedClassifierCV(SVC(kernel="rbf", random_state=42), cv=3, ensemble=False)))
    return Pipeline(steps)


GRIDS = {
    "original": {"model__estimator__C": [0.1, 1.0, 10.0, 100.0], "model__estimator__gamma": ["scale", "auto", 0.01, 0.001]},
    "gamma_ext": {"model__estimator__C": [0.1, 1.0, 10.0, 100.0],
                  "model__estimator__gamma": ["scale", "auto", 0.01, 0.001, 3e-4, 1e-4, 3e-5, 1e-5]},
    "gamma_C_ext": {"model__estimator__C": [0.1, 1.0, 10.0, 100.0, 1000.0],
                    "model__estimator__gamma": ["scale", "auto", 0.01, 0.001, 3e-4, 1e-4, 3e-5, 1e-5]},
}
L = [(rep, f) for rep in range(3) for f in range(5)]
out = []
t0 = time.time()
for rep, f in L:
    parts = {p["partisi"]: p for p in blob(f"genes/{rep}_{f}.json")}
    table = {hashlib.sha1("|".join(p["train_sample_ids"]).encode()).hexdigest(): p["selected_genes"] for p in parts.values()}
    train_ids = parts["outer_full"]["train_sample_ids"]
    # Only the recorded genes of this fold's four partitions are ever selected, so the other
    # ~60,000 columns can be dropped up front without changing any value the model sees.
    union = sorted({g for p in parts.values() for g in p["selected_genes"]})
    counts_f = counts.loc[:, union]
    for smote in (False, True):
        rec = cell[("svm", "raw", smote, rep, f)]
        test_ids = [r["sample_id"] for r in blob(rec["artifact_paths"]["predictions.json"])["rows"]]
        Xtr, ytr, Xte, yte = counts_f.loc[train_ids], labels.loc[train_ids], counts_f.loc[test_ids], labels.loc[test_ids]
        res = {"rep": rep, "fold": f, "smote": smote, "recorded_f1": rec["metrics"]["f1_macro"],
               "recorded_params": rec["best_params"], "rf_f1": cell[("rf", "raw", smote, rep, f)]["metrics"]["f1_macro"]}
        for name, grid in GRIDS.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                gs = GridSearchCV(pipe(smote, table), grid, cv=StratifiedKFold(3, shuffle=False), scoring="f1_macro", n_jobs=1, refit=False)
                gs.fit(Xtr, ytr)
                best = clone(pipe(smote, table)).set_params(**gs.best_params_).fit(Xtr, ytr)
            res[name] = {"params": gs.best_params_, "inner": float(gs.best_score_),
                         "outer_f1": float(f1_score(yte, best.predict(Xte), average="macro", zero_division=0))}
        out.append(res)
        o = res["original"]
        print(f"r{rep} f{f} S{int(smote)} | recorded {res['recorded_f1']:.5f} reproduced {o['outer_f1']:.5f} "
              f"params_match={o['params'] == res['recorded_params']} | gamma_ext {res['gamma_ext']['outer_f1']:.5f} "
              f"{res['gamma_ext']['params']} | gamma_C_ext {res['gamma_C_ext']['outer_f1']:.5f} {res['gamma_C_ext']['params']} "
              f"| RF {res['rf_f1']:.5f} | {time.time() - t0:.0f}s", flush=True)

Path(sys.argv[2]).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
print("\n=== SUMMARY ===")
for smote in (False, True):
    sub = [r for r in out if r["smote"] == smote]
    mean = lambda v: sum(v) / len(v)
    rec = [r["recorded_f1"] for r in sub]; rf = [r["rf_f1"] for r in sub]
    print(f"S{int(smote)}: max |reproduced - recorded| = {max(abs(r['original']['outer_f1'] - r['recorded_f1']) for r in sub):.2e}; "
          f"params match {sum(r['original']['params'] == r['recorded_params'] for r in sub)}/15")
    print(f"   recorded SVM mean {mean(rec):.5f} | RF mean {mean(rf):.5f} | RF-SVM {100 * (mean(rf) - mean(rec)):.3f} pp")
    for name in ("gamma_ext", "gamma_C_ext"):
        v = [r[name]["outer_f1"] for r in sub]
        below = sum(isinstance(r[name]["params"]["model__estimator__gamma"], float) and r[name]["params"]["model__estimator__gamma"] < 0.001 for r in sub)
        d = [a - b for a, b in zip(v, rec)]
        print(f"   {name}: SVM mean {mean(v):.5f} (change {100 * mean(d):+.3f} pp; up/tie/down {sum(x > 0 for x in d)}/{sum(x == 0 for x in d)}/{sum(x < 0 for x in d)}) "
              f"| gamma<0.001 chosen in {below}/15 | RF-SVM gap {100 * (mean(rf) - mean(v)):.3f} pp; RF higher in {sum(a > b for a, b in zip(rf, v))}/15")

"""Classic predictor types on our features, for the report's model comparison (E0292).

    python tools/scratch/classic_models.py E0266 [--n-train 200000] [--n-val 200000]

For each dev year (2019, 2020, 2021) every model trains on the same random sample of training rows (cell = case, unit,
hour) from the fold's training years and is scored on the same random sample of rows from the validation year (micro
ROC AUC). LightGBM on the same sample is the reference, so the comparison is fair; the full-data scores are in the registry.
Missing values are filled with the training medians and every feature is standardised (trees do not need it, the others do).
Writes experiments/E0292_classic_models/results.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from run_exp import load_data, find_exp  # noqa: E402
from src.data import UNITS, H  # noqa: E402
from src.features import unit_static, build_matrix  # noqa: E402
from src.folds import make_folds  # noqa: E402

from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.naive_bayes import GaussianNB  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.svm import SVC, LinearSVC  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402
import lightgbm as lgb  # noqa: E402

CELLS = len(UNITS) * H


def rows_of(cases, rng, n):
    """n random row indices (case-major, unit, hour) from the given cases."""
    c = rng.choice(cases, n)
    return c * CELLS + rng.integers(0, CELLS, n)


def models(threads):
    return {
        "Naive Bayes (Gaussian)": lambda: GaussianNB(),
        "Logistic regression": lambda: LogisticRegression(C=1.0, max_iter=1000),
        "Linear SVM": lambda: LinearSVC(C=0.1, max_iter=5000),
        "SVM, RBF kernel (20k rows)": lambda: SVC(C=1.0, kernel="rbf", gamma="scale", cache_size=4000),
        "KNN (k = 50)": lambda: KNeighborsClassifier(n_neighbors=50, algorithm="brute", n_jobs=threads),
        "Decision tree (depth 12)": lambda: DecisionTreeClassifier(max_depth=12, min_samples_leaf=100, random_state=0),
        "Random forest (300 trees)": lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=20,
                                                                     max_features="sqrt", n_jobs=threads, random_state=0),
        "AdaBoost (300 trees of depth 3)": lambda: AdaBoostClassifier(DecisionTreeClassifier(max_depth=3), n_estimators=300,
                                                                      learning_rate=0.5, random_state=0),
        "MLP (256-128)": lambda: MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-4, batch_size=1024, max_iter=60,
                                               early_stopping=True, random_state=0),
    }


def score(m, X):
    if hasattr(m, "predict_proba"):
        return m.predict_proba(X)[:, 1]
    return m.decision_function(X)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_id")
    ap.add_argument("--n-train", type=int, default=200_000)
    ap.add_argument("--n-val", type=int, default=200_000)
    ap.add_argument("--threads", type=int, default=28)
    a = ap.parse_args()
    cfg = yaml.safe_load((find_exp(a.exp_id) / "config.yaml").read_text())
    D = load_data(ROOT / "data")
    t0 = time.time()
    X, names = build_matrix(D["T"], unit_static(D["topology"]), cfg["features"]["groups"], cfg["features"].get("params", {}))
    y = D["Y"].reshape(-1).astype(np.int8)
    print(f"features {X.shape}, {time.time() - t0:.0f} s", flush=True)
    _, _, folds = make_folds(D["train_cases"]["starttime"])
    rng = np.random.default_rng(0)
    res = {"features": cfg["features"]["groups"], "n_features": len(names), "n_train": a.n_train, "n_val": a.n_val, "years": {}}
    for tr, va, year in folds:
        itr, iva = rows_of(tr, rng, a.n_train), rows_of(va, rng, a.n_val)
        Xtr, Xva = X[itr].astype(np.float64), X[iva].astype(np.float64)
        ytr, yva = y[itr], y[iva]
        med = np.nanmedian(Xtr, 0)
        med = np.where(np.isfinite(med), med, 0.0)
        for M in (Xtr, Xva):
            bad = ~np.isfinite(M)
            M[bad] = np.take(med, np.nonzero(bad)[1])
        mu, sd = Xtr.mean(0), Xtr.std(0)
        sd[sd == 0] = 1.0
        Xtr, Xva = (Xtr - mu) / sd, (Xva - mu) / sd
        out = {}
        t = time.time()
        p = dict(objective="binary", learning_rate=0.05, num_leaves=127, min_data_in_leaf=100, feature_fraction=0.8,
                 bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0, verbose=-1, seed=0, num_threads=a.threads)
        b = lgb.train(p, lgb.Dataset(Xtr, ytr), num_boost_round=900)
        out["LightGBM (reference, same sample)"] = {"auc": roc_auc_score(yva, b.predict(Xva)), "sec": time.time() - t}
        print(year, "LightGBM", round(out["LightGBM (reference, same sample)"]["auc"], 5), flush=True)
        for name, make in models(a.threads).items():
            t = time.time()
            m = make()
            n = 20_000 if name.startswith("SVM, RBF") else len(ytr)
            try:
                m.fit(Xtr[:n], ytr[:n])
                out[name] = {"auc": roc_auc_score(yva, score(m, Xva)), "sec": time.time() - t}
            except Exception as e:  # keep the other models if one fails
                out[name] = {"error": repr(e)[:300], "sec": time.time() - t}
            print(year, name, out[name], flush=True)
        res["years"][int(year)] = out
        d = ROOT / "experiments" / "E0292_classic_models"
        d.mkdir(exist_ok=True)
        (d / "results.json").write_text(json.dumps(res, indent=1))
    names_ = list(res["years"][int(folds[0][2])])
    res["mean"] = {k: float(np.mean([res["years"][y][k]["auc"] for y in res["years"] if "auc" in res["years"][y][k]]))
                   for k in names_}
    (ROOT / "experiments" / "E0292_classic_models" / "results.json").write_text(json.dumps(res, indent=1))
    for k, v in sorted(res["mean"].items(), key=lambda kv: -kv[1]):
        print(f"{v:.5f}  {k}")


if __name__ == "__main__":
    main()

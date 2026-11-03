"""Do LightGBM and XGBoost give the same model twice on 4 threads, and which LightGBM mode is the faster one? A few rounds on
all training cases (E0222 features). Run it on two different nodes and compare the printed hashes.
    python tools/analysis/tree_determinism.py"""
import hashlib
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import lightgbm as lgb
import numpy as np
import xgboost as xgb
import yaml
from src.features import unit_static, build_matrix
from tools.run_exp import load_data

ROUNDS = 40
D = load_data(ROOT / "data")
T = D["T"]
cfg = yaml.safe_load(open(ROOT / "experiments/E0222_lgbm_lpt_milpq/config.yaml"))
X, names = build_matrix(T, unit_static(D["topology"]), cfg["features"]["groups"], {})
n_train = len(D["Y"])
rows = n_train * 14 * 168
Xtr, ytr = X[:rows], D["Y"].reshape(-1).astype(np.float32)
Xpr = X[rows:rows + 14 * 168 * 200]
h = lambda p: hashlib.sha1(np.asarray(p).tobytes()).hexdigest()[:12]
base = dict(cfg["model"]["params"], num_threads=4, objective="binary", verbose=-1, bagging_seed=0, feature_fraction_seed=0, extra_seed=0)
for label, extra in (("auto", {"verbose": 1}), ("auto", {}), ("col_wise deterministic", dict(deterministic=True, force_col_wise=True)),
                     ("col_wise deterministic", dict(deterministic=True, force_col_wise=True)),
                     ("row_wise deterministic", dict(deterministic=True, force_row_wise=True)),
                     ("row_wise deterministic", dict(deterministic=True, force_row_wise=True))):
    ds = lgb.Dataset(Xtr, label=ytr, feature_name=names, categorical_feature=["unit_id"], params={"max_bin": 255, "verbose": -1, "num_threads": 4})
    t0 = time.time()
    m = lgb.train(dict(base, **extra), ds, num_boost_round=ROUNDS)
    t1 = time.time()
    print(f"lightgbm {label:24s} {t1 - t0:6.1f} s for {ROUNDS} rounds  pred hash {h(m.predict(Xpr, num_threads=4))}", flush=True)
    del ds, m
xp = yaml.safe_load(open(ROOT / "experiments/E0228_xgb_level_lpt_milpq/config.yaml"))["model"]["params"]
for k in range(2):
    ds = xgb.QuantileDMatrix(Xtr, label=ytr, feature_names=names, max_bin=256, nthread=4)
    t0 = time.time()
    m = xgb.train(dict(xp, objective="binary:logistic", seed=0, tree_method="hist", nthread=4), ds, num_boost_round=ROUNDS)
    print(f"xgboost {time.time() - t0:6.1f} s for {ROUNDS} rounds  pred hash {h(m.predict(xgb.DMatrix(Xpr, feature_names=names)))}", flush=True)

"""Build a self-contained Short_notebook.ipynb for one experiment.

    python tools/build_notebook.py E0001

The notebook inlines the needed src/ modules (local imports removed), hard codes the constants from
config.yaml, trains on all training cases and writes submission.csv. It does not import any local file.
For a blend experiment (model.type blend) every member is trained in turn with its own features, model and seeds,
and the test predictions are averaged in logit space with the blend's final weights (from metrics.json).
"""
import json
import re
import sys
from pathlib import Path

import nbformat
import yaml

ROOT = Path(__file__).resolve().parent.parent
MODULES = ["data", "shop_milp", "features", "models", "train"]

TEAM_HEADER = """# Short notebook: {exp_id}

**TODO (Alper): fill in before hand-in**
- Full names: `TODO <full names>`
- Student IDs (from student card): `TODO <student IDs>`
- Kaggle team name: `TODO [<group nr>] <team name>`

This notebook reproduces the Kaggle submission of experiment **{exp_id}** ({change}).
It starts from the raw competition data, trains on all 2,922 training cases and writes `submission.csv`.

- Model: {model_family}, seeds {seeds}, {n_rounds} boosting rounds
- Uses within-week volume (`uses_future_volume`): {ufv}
- Hardware: CPU only, 4 threads. No GPU needed.
- Hyperparameters are fixed constants below; how they were found is described in the report.
- Set `DATA_DIR` to the folder that holds `kernel/`, `extended/`, `prediction_mapping.csv` and `sample_submission.csv`.
"""

SETUP = '''import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
import random
import time
from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path(os.environ.get("UC_DATA_DIR", "data"))   # folder with kernel/, extended/, prediction_mapping.csv
OUT_FILE = Path("submission.csv")
N_THREADS = 4
random.seed(0)
np.random.seed(0)
T0 = time.time()
'''

RUN = '''raw = load_raw(DATA_DIR)
tr = case_tensors(raw, raw["train_cases"]["starttime"])
te = case_tensors(raw, raw["test_cases"]["starttime"])
T = {k: (np.concatenate([tr[k], te[k]]) if k != "start" else pd.concat([tr[k], te[k]], ignore_index=True)) for k in tr}
Y = raw["Y"]
n_tr, n_te = len(raw["train_cases"]), len(raw["test_cases"])
S = unit_static(raw["topology"])
X, names = build_matrix(T, S, FEATURE_GROUPS, FEATURE_PARAMS)
if FEATURE_DROP:
    keep = [i for i, nm in enumerate(names) if nm not in FEATURE_DROP]
    X, names = X[:, keep], [names[i] for i in keep]
print("feature matrix", X.shape, f"{time.time() - T0:.0f}s")
'''

FIT = '''all_idx = np.flatnonzero(~np.isin(pd.DatetimeIndex(raw["train_cases"]["starttime"]).year, TRAIN_EXCLUDE_YEARS))
te_idx = np.arange(n_tr, n_tr + n_te)
yrow = Y.reshape(-1).astype(np.float32)

def rows_of(A, case_idx):
    """The rows of these cases. A slice (no copy) when the cases are consecutive, which saves several GB of memory;
    the values are the same either way."""
    r = case_rows(case_idx)
    if len(r) and r[-1] - r[0] + 1 == len(r) and (np.diff(r) == 1).all():
        return A[r[0]:r[-1] + 1]
    return A[r]


model = make_model(MODEL_CFG, names)
ds = model.dataset(("all",), rows_of(X, all_idx), rows_of(yrow, all_idx), all_idx)
preds = []
for s in SEEDS:
    m = model.fit(ds, s)
    preds.append(model.predict(m, rows_of(X, te_idx), te_idx))
    print(f"seed {s} done, {time.time() - T0:.0f}s")
tp = np.clip(np.mean(preds, 0).reshape(n_te, -1), 0, 1)
sub = pd.DataFrame(tp, columns=raw["sample_cols"][1:])
sub.insert(0, "Run No", raw["test_cases"]["Run No"].to_numpy())
assert list(sub.columns) == raw["sample_cols"] and len(sub) == 725
sub.to_csv(OUT_FILE, index=False, float_format="%.6f")
print("wrote", OUT_FILE, sub.shape, f"total {time.time() - T0:.0f}s")
'''


BLEND_RUN = '''raw = load_raw(DATA_DIR)
tr = case_tensors(raw, raw["train_cases"]["starttime"])
te = case_tensors(raw, raw["test_cases"]["starttime"])
T = {k: (np.concatenate([tr[k], te[k]]) if k != "start" else pd.concat([tr[k], te[k]], ignore_index=True)) for k in tr}
Y = raw["Y"]
n_tr, n_te = len(raw["train_cases"]), len(raw["test_cases"])
S = unit_static(raw["topology"])
all_idx = np.arange(n_tr)
te_idx = np.arange(n_tr, n_tr + n_te)
yrow = Y.reshape(-1).astype(np.float32)

def rows_of(A, case_idx):
    """The rows of these cases. A slice (no copy) when the cases are consecutive, which saves several GB of memory;
    the values are the same either way."""
    r = case_rows(case_idx)
    if len(r) and r[-1] - r[0] + 1 == len(r) and (np.diff(r) == 1).all():
        return A[r[0]:r[-1] + 1]
    return A[r]


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def member_test_pred(mb):
    """Trains one blend member on all training cases (one fit per seed), returns mean test probability (n_te, 14, 168)."""
    if mb["model"]["type"] == "seqnn":
        Xn, nm = nn_channels(T, MAX_VOL, mb["model"].get("channels_version", 1))
        drop = tuple(mb["model"].get("drop_channel_prefixes", []))
        if drop:
            keep = [i for i, c in enumerate(nm) if not c.startswith(drop)]
            Xn = Xn[:, :, keep]
        import torch
        torch.set_num_threads(N_THREADS)
        return np.mean([fit_predict_nn(Xn[:n_tr], Y.astype(np.float32), Xn[n_tr:], mb["model"], s, "cpu")
                        for s in mb["seeds"]], 0)
    X, names = build_matrix(T, S, mb["groups"], mb["params"])
    if mb["drop"]:
        keep = [i for i, nm in enumerate(names) if nm not in mb["drop"]]
        X, names = X[:, keep], [names[i] for i in keep]
    print(mb["id"], "feature matrix", X.shape, f"{time.time() - T0:.0f}s")
    model = make_model(mb["model"], names)
    ds = model.dataset(("all",), rows_of(X, all_idx), rows_of(yrow, all_idx), all_idx)
    preds = []
    for s in mb["seeds"]:
        m = model.fit(ds, s)
        preds.append(model.predict(m, rows_of(X, te_idx), te_idx))
        print(f"  {mb['id']} seed {s} done, {time.time() - T0:.0f}s")
    return np.mean(preds, 0).reshape(n_te, len(UNITS), H)
'''

BLEND_FIT = '''L = 0.0
for mb in MEMBERS:
    L = L + mb["weight"] * logit(member_test_pred(mb))
tp = (1 / (1 + np.exp(-L))).reshape(n_te, -1)
sub = pd.DataFrame(tp, columns=raw["sample_cols"][1:])
sub.insert(0, "Run No", raw["test_cases"]["Run No"].to_numpy())
assert list(sub.columns) == raw["sample_cols"] and len(sub) == 725
sub.to_csv(OUT_FILE, index=False, float_format="%.6f")
print("wrote", OUT_FILE, sub.shape, f"total {time.time() - T0:.0f}s")
'''


def notebook_model_cfg(cfg):
    model_cfg = json.loads(json.dumps(cfg["model"]))
    if "params" in model_cfg:
        for k in ("num_threads", "nthread", "n_jobs"):
            if k in model_cfg["params"]:
                model_cfg["params"][k] = 4
        if cfg["model"]["type"] == "xgb":
            model_cfg["params"]["nthread"] = 4
    return model_cfg


def strip_local_imports(src):
    out = []
    for line in src.splitlines():
        if re.match(r"^\s*(from src[\.\w]* import|import src)", line):
            continue
        out.append(line)
    # src/ reads some files relative to the repo root; the notebook reads them from DATA_DIR
    return "\n".join(out).strip().replace('"data/kernel/', 'DATA_DIR / "kernel/') + "\n"


def find_dir(exp_id):
    return sorted((ROOT / "experiments").glob(f"{exp_id}_*"))[0]


def main_blend(exp_id, exp_dir, cfg):
    from tools.run_exp import FUTURE_VOLUME_GROUPS
    weights = json.loads((exp_dir / "metrics.json").read_text())["final_weights_used"]
    members, ufv, modules = [], False, list(MODULES)
    for m in cfg["members"]:
        mc = yaml.safe_load((find_dir(m) / "config.yaml").read_text())
        f = mc.get("features", {})
        members.append({"id": m, "weight": round(float(weights[m]), 6), "groups": f.get("groups", []),
                        "params": f.get("params", {}), "drop": f.get("drop", []), "model": notebook_model_cfg(mc),
                        "seeds": mc.get("seeds", [0, 1, 2])})
        ufv = ufv or bool(set(f.get("groups", [])) & FUTURE_VOLUME_GROUPS) or mc.get("uses_future_volume", False)
        if mc["model"]["type"] == "seqnn" and "nn" not in modules:
            modules.append("nn")
    nb = nbformat.v4.new_notebook()
    desc = ", ".join(f"{mb['id']} ({mb['model']['type']}, weight {mb['weight']})" for mb in members)
    nb.cells.append(nbformat.v4.new_markdown_cell(TEAM_HEADER.format(
        exp_id=exp_id, change=cfg.get("change", ""), model_family="logit blend of " + desc,
        seeds="per member", n_rounds="per member", ufv=str(ufv).lower())))
    nb.cells.append(nbformat.v4.new_code_cell(SETUP))
    nb.cells.append(nbformat.v4.new_markdown_cell("## Constants (blend members, from the experiment configs)"))
    nb.cells.append(nbformat.v4.new_code_cell(f"MEMBERS = {members!r}\n"))
    titles = {"data": "Data loading and per-case tensors", "features": "Feature engineering",
              "models": "Models", "train": "Helpers", "nn": "Sequence neural network",
              "shop_milp": "Full-system unit commitment MILP / LP per case"}
    for mod in modules:
        nb.cells.append(nbformat.v4.new_markdown_cell(f"## {titles[mod]}"))
        nb.cells.append(nbformat.v4.new_code_cell(strip_local_imports((ROOT / "src" / f"{mod}.py").read_text())))
    nb.cells.append(nbformat.v4.new_markdown_cell("## Data and member training"))
    nb.cells.append(nbformat.v4.new_code_cell(BLEND_RUN))
    nb.cells.append(nbformat.v4.new_markdown_cell("## Train every member on all training cases, blend in logit space"))
    nb.cells.append(nbformat.v4.new_code_cell(BLEND_FIT))
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    out = exp_dir / "Short_notebook.ipynb"
    nbformat.write(nb, out)
    print("wrote", out)


def main(exp_id):
    exp_dir = find_dir(exp_id)
    cfg = yaml.safe_load((exp_dir / "config.yaml").read_text())
    if cfg["model"]["type"] == "blend":
        return main_blend(exp_id, exp_dir, cfg)
    model_cfg = notebook_model_cfg(cfg)
    feats = cfg["features"]
    from tools.run_exp import FUTURE_VOLUME_GROUPS  # noqa: F401  (only to check flag consistency)
    ufv = bool(set(feats["groups"]) & FUTURE_VOLUME_GROUPS) or cfg.get("uses_future_volume", False)

    nb = nbformat.v4.new_notebook()
    nb.cells.append(nbformat.v4.new_markdown_cell(TEAM_HEADER.format(
        exp_id=exp_id, change=cfg.get("change", ""), model_family=cfg["model"]["type"],
        seeds=cfg.get("seeds"), n_rounds=cfg["model"].get("num_boost_round", "-"), ufv=str(ufv).lower())))
    nb.cells.append(nbformat.v4.new_code_cell(SETUP))
    nb.cells.append(nbformat.v4.new_markdown_cell("## Constants (from the experiment config)"))
    const = (f"FEATURE_GROUPS = {feats['groups']!r}\n"
             f"FEATURE_PARAMS = {feats.get('params', {})!r}\n"
             f"FEATURE_DROP = {feats.get('drop', [])!r}\n"
             f"MODEL_CFG = {model_cfg!r}\n"
             f"SEEDS = {cfg.get('seeds', [0, 1, 2])!r}\n"
             f"TRAIN_EXCLUDE_YEARS = {cfg.get('train_exclude_years', [])!r}   # years left out of training\n")
    nb.cells.append(nbformat.v4.new_code_cell(const))
    titles = {"data": "Data loading and per-case tensors", "features": "Feature engineering",
              "models": "Models", "train": "Helpers", "shop_milp": "Full-system unit commitment MILP / LP per case"}
    for mod in MODULES:
        nb.cells.append(nbformat.v4.new_markdown_cell(f"## {titles[mod]}"))
        nb.cells.append(nbformat.v4.new_code_cell(strip_local_imports((ROOT / "src" / f"{mod}.py").read_text())))
    nb.cells.append(nbformat.v4.new_markdown_cell("## Build features for all training and test cases"))
    nb.cells.append(nbformat.v4.new_code_cell(RUN))
    nb.cells.append(nbformat.v4.new_markdown_cell("## Train on all training cases and predict the test cases"))
    nb.cells.append(nbformat.v4.new_code_cell(FIT))
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    out = exp_dir / "Short_notebook.ipynb"
    nbformat.write(nb, out)
    print("wrote", out)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    main(sys.argv[1])

"""Blend experiments in logit space with weights fitted on out-of-fold predictions.

    python tools/blend.py E0040 [--holdout]

Config (experiments/<EXP>/config.yaml): members: [E0018, E0029, E0032], model.type: blend.
Weights are non-negative and sum to 1, found by maximising micro AUC with Nelder-Mead on softmax-parametrised
weights. Honest blend CV: for each dev year the weights are fitted on the OOF predictions of the other two years
and applied to that year (leave-one-fold-out). The plain logit average is always reported next to it.
Final weights (for holdout and test) are fitted on all three dev years.
"""
import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.train import micro_auc, per_unit_auc  # noqa: E402
from tools.run_exp import load_data, find_exp, git_hash, register, EXP  # noqa: E402


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_weights(Ls, y, sub=4):
    """Ls: list of logit arrays (cases, cells). Returns weights on the simplex."""
    k = len(Ls)
    Lsub = [L[:, ::sub].ravel() for L in Ls]
    ysub = y[:, ::sub].ravel()

    def neg(z):
        w = np.exp(z) / np.exp(z).sum()
        return -micro_auc(ysub, sum(wi * L for wi, L in zip(w, Lsub)))

    r = minimize(neg, np.zeros(k), method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-6, "maxiter": 200})
    w = np.exp(r.x) / np.exp(r.x).sum()
    return w


def load(member, name, run_nos):
    d = find_exp(member)
    df = pd.read_parquet(d / "artifacts" / name).set_index("Run No")
    return df.loc[run_nos].to_numpy(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_id")
    ap.add_argument("--holdout", action="store_true")
    a = ap.parse_args()
    exp_dir = find_exp(a.exp_id)
    cfg = yaml.safe_load((exp_dir / "config.yaml").read_text())
    members = cfg["members"]
    D = load_data(ROOT / "data")
    Y = D["Y"].reshape(len(D["Y"]), -1)
    oof0 = pd.read_parquet(find_exp(members[0]) / "artifacts" / "oof.parquet")
    run_nos = oof0["Run No"].to_numpy()
    idx = run_nos - 1
    years = pd.DatetimeIndex(D["train_cases"]["starttime"]).year.to_numpy()[idx]
    Ls = [logit(load(m, "oof.parquet", run_nos)) for m in members]
    y = Y[idx]
    res = {"members": members, "folds": {}, "member_oof_auc": {}}
    for m, L in zip(members, Ls):
        res["member_oof_auc"][m] = {int(yr): micro_auc(y[years == yr], L[years == yr]) for yr in (2019, 2020, 2021)}
    blend_oof = np.zeros_like(Ls[0])
    for yr in (2019, 2020, 2021):
        te, tr = years == yr, years != yr
        w = fit_weights([L[tr] for L in Ls], y[tr])
        blend_oof[te] = sum(wi * L[te] for wi, L in zip(w, Ls))
        plain = sum(L[te] for L in Ls) / len(Ls)
        res["folds"][yr] = {"auc_seed_mean": micro_auc(y[te], blend_oof[te]), "plain_avg": micro_auc(y[te], plain),
                            "weights": [float(x) for x in w]}
        print(f"  {yr}: weighted {res['folds'][yr]['auc_seed_mean']:.5f}  plain {res['folds'][yr]['plain_avg']:.5f}  "
              f"w={np.round(w, 3).tolist()}", flush=True)
    res["cv_mean"] = float(np.mean([v["auc_seed_mean"] for v in res["folds"].values()]))
    res["cv_plain_avg"] = float(np.mean([v["plain_avg"] for v in res["folds"].values()]))
    res["seed_std"] = None
    w_all = fit_weights(Ls, y)
    res["weights_all"] = dict(zip(members, [float(x) for x in w_all]))
    res["per_unit_auc"] = per_unit_auc(y, 1 / (1 + np.exp(-blend_oof)))
    print(f"CV weighted {res['cv_mean']:.5f} plain {res['cv_plain_avg']:.5f}; final weights {res['weights_all']}", flush=True)
    use_plain = cfg.get("use_plain_average", False)
    wf = np.ones(len(members)) / len(members) if use_plain else w_all
    cols = D["sample_cols"][1:]
    if a.holdout:
        h0 = pd.read_parquet(find_exp(members[0]) / "artifacts" / "holdout_pred.parquet")
        hr = h0["Run No"].to_numpy()
        H = sum(wi * logit(load(m, "holdout_pred.parquet", hr)) for wi, m in zip(wf, members))
        res["holdout_2022"] = micro_auc(Y[hr - 1], H)
        res["holdout_members"] = {m: micro_auc(Y[hr - 1], load(m, "holdout_pred.parquet", hr)) for m in members}
        print(f"HOLDOUT 2022: {res['holdout_2022']:.5f}  members {res['holdout_members']}", flush=True)
    t0 = pd.read_parquet(find_exp(members[0]) / "artifacts" / "test_pred.parquet")
    tr_ = t0["Run No"].to_numpy()
    Tl = sum(wi * logit(load(m, "test_pred.parquet", tr_)) for wi, m in zip(wf, members))
    sub = pd.DataFrame(1 / (1 + np.exp(-Tl)), columns=cols)
    sub.insert(0, "Run No", tr_)
    art = exp_dir / "artifacts"
    art.mkdir(exist_ok=True)
    sub.to_parquet(art / "test_pred.parquet")
    sub.to_csv(art / "submission.csv", index=False, float_format="%.6f")
    df = pd.DataFrame(1 / (1 + np.exp(-blend_oof)), columns=cols)
    df.insert(0, "Run No", run_nos)
    df.to_parquet(art / "oof.parquet")
    res.update({"runtime_min": 0.0, "hardware": "local", "git_commit": git_hash(), "date": f"{dt.datetime.now():%Y-%m-%d %H:%M}",
                "final_weights_used": dict(zip(members, [float(x) for x in wf]))})
    (exp_dir / "metrics.json").write_text(json.dumps(res, indent=1, default=str))
    register(exp_dir)


if __name__ == "__main__":
    main()

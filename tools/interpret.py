"""Model interpretation for one LightGBM experiment: SHAP values (LightGBM pred_contrib) and partial dependence.

    python tools/interpret.py E0046 [--year 2021] [--rows 300000]

Trains the experiment's model (seed 0) on the training rows of the given dev fold, then on a random subsample of that
fold's validation rows computes
  - mean |SHAP| per feature (overall and per unit), and the share per feature group,
  - partial dependence of the predicted ON probability on chosen margin features, per plant.
Writes experiments/<EXP>/interpret/{shap_mean.csv, shap_unit.csv, shap_groups.csv, pdp.csv, *.png}.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data import UNITS, H  # noqa: E402
from src.features import unit_static, build_matrix, GROUPS  # noqa: E402
from src.folds import make_folds  # noqa: E402
from src.models import make_model  # noqa: E402
from src.train import case_rows  # noqa: E402
from tools.run_exp import load_data, find_exp  # noqa: E402

PDP_FEATURES = ["lpt_m", "lpm_m", "p_minus_wve", "sys_tv65_m", "p_minus_wve_out", "sys_hv50_m"]
PDP_UNITS = ["Tokke_G1", "Vinje_G1", "Haukeli_G1", "Hogga_G1", "Byrte_G1", "Kjela_G1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_id")
    ap.add_argument("--year", type=int, default=2021)
    ap.add_argument("--rows", type=int, default=300000)
    a = ap.parse_args()
    exp_dir = find_exp(a.exp_id)
    out = exp_dir / "interpret"
    out.mkdir(exist_ok=True)
    cfg = yaml.safe_load((exp_dir / "config.yaml").read_text())
    D = load_data(ROOT / "data")
    S = unit_static(D["topology"])
    groups = cfg["features"]["groups"]
    X, names = build_matrix(D["T"], S, groups, cfg["features"].get("params", {}))
    group_of = {}
    T_small = {k: (v[:2] if hasattr(v, "__len__") and len(v) == len(D["T"]["P"]) else v) for k, v in D["T"].items()}
    for g in groups:
        for nm, _ in GROUPS[g](T_small, S):
            group_of[nm] = g
    yrow = D["Y"].reshape(-1).astype(np.float32)
    _, _, folds = make_folds(D["train_cases"]["starttime"])
    tr, va, _ = [f for f in folds if f[2] == a.year][0]
    model = make_model(cfg["model"], names)
    booster = model.fit(model.dataset(("fold", a.year), X[case_rows(tr)], yrow[case_rows(tr)], tr), 0)

    rng = np.random.default_rng(0)
    rows = case_rows(va)
    rows = rows[rng.choice(len(rows), min(a.rows, len(rows)), replace=False)]
    Xs = X[rows]
    contrib = booster.predict(Xs, pred_contrib=True)[:, :-1]          # last column = expected value
    absc = np.abs(contrib)
    shap_mean = pd.Series(absc.mean(0), index=names).sort_values(ascending=False)
    shap_mean.rename("mean_abs_shap").to_csv(out / "shap_mean.csv")
    uid = Xs[:, names.index("unit_id")].astype(int)
    per_unit = pd.DataFrame({UNITS[u]: absc[uid == u].mean(0) for u in range(len(UNITS))}, index=names)
    per_unit.to_csv(out / "shap_unit.csv")
    grp = shap_mean.groupby(lambda nm: group_of.get(nm, "?")).sum().sort_values(ascending=False)
    (grp / grp.sum()).rename("share").to_csv(out / "shap_groups.csv")
    top_unit = {u: per_unit[u].sort_values(ascending=False).index[:5].tolist() for u in UNITS}

    # partial dependence: set the feature to grid values for the sampled rows of one unit, average the prediction
    pdp_rows = []
    for f in [f for f in PDP_FEATURES if f in names]:
        j = names.index(f)
        grid = np.quantile(X[case_rows(va), j], np.linspace(0.02, 0.98, 25))
        for u in PDP_UNITS:
            sel = Xs[uid == UNITS.index(u)][:4000].copy()
            for g in grid:
                sel[:, j] = g
                pdp_rows.append({"feature": f, "unit": u, "value": float(g), "p_on": float(booster.predict(sel).mean())})
    pdp = pd.DataFrame(pdp_rows)
    pdp.to_csv(out / "pdp.csv", index=False)

    # price-shift response: add a constant to every hourly price of 150 validation cases, rebuild all features from the
    # shifted inputs (the margin features are redundant, so moving one alone shows almost nothing), average P(ON) per unit
    cases = np.sort(rng.choice(va, min(150, len(va)), replace=False))
    Tc = {k: (v[cases] if hasattr(v, "__len__") and len(v) == len(D["T"]["P"]) else v) for k, v in D["T"].items()}
    if "start" in Tc and hasattr(Tc["start"], "iloc"):
        Tc["start"] = D["T"]["start"].iloc[cases].reset_index(drop=True)
    shift_rows = []
    for dp in np.linspace(-40, 40, 17):
        Ts = dict(Tc, P=(Tc["P"] + dp).astype(Tc["P"].dtype))
        Xc, _ = build_matrix(Ts, S, groups, cfg["features"].get("params", {}))
        pc = booster.predict(Xc).reshape(len(cases), len(UNITS), H).mean((0, 2))
        shift_rows += [{"shift": float(dp), "unit": u, "p_on": float(pc[i])} for i, u in enumerate(UNITS)]
    shift = pd.DataFrame(shift_rows)
    shift.to_csv(out / "price_shift.csv", index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 8))
    shap_mean.head(25)[::-1].plot.barh(ax=ax)
    ax.set_xlabel("mean |SHAP| (log-odds)")
    ax.set_title(f"{a.exp_id}: top 25 features, validation year {a.year}")
    fig.tight_layout()
    fig.savefig(out / "shap_top25.png", dpi=120)
    feats = [f for f in PDP_FEATURES if f in names]
    fig, axes = plt.subplots(1, len(feats), figsize=(4.5 * len(feats), 3.8))
    for ax, f in zip(np.atleast_1d(axes), feats):
        for u in PDP_UNITS:
            d = pdp[(pdp.feature == f) & (pdp.unit == u)]
            ax.plot(d.value, d.p_on, label=u)
        ax.set_xlabel(f + " (EUR/MWh)")
        ax.set_ylabel("mean predicted P(ON)")
        ax.set_xlim(np.quantile(pdp[pdp.feature == f].value, [0.0, 1.0]))
    np.atleast_1d(axes)[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "pdp.png", dpi=120)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for u in UNITS:
        d = shift[shift.unit == u]
        ax.plot(d["shift"], d.p_on, label=u, ls="--" if u.endswith(("G2", "G3", "G4")) else "-",
                color=plt.cm.tab20(UNITS.index(u) / 20))
    ax.set_xlabel("constant added to every hourly price (EUR/MWh)")
    ax.set_ylabel("mean predicted P(ON)")
    ax.set_title(f"{a.exp_id}: response to a price shift, {len(cases)} cases of {a.year}")
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(out / "price_shift.png", dpi=120)
    (out / "summary.json").write_text(json.dumps({"year": a.year, "rows": int(len(rows)),
                                                  "group_share": (grp / grp.sum()).round(4).to_dict(),
                                                  "top10": shap_mean.head(10).round(4).to_dict(),
                                                  "top5_per_unit": top_unit}, indent=1))
    print(json.dumps({"group_share": (grp / grp.sum()).round(3).to_dict(), "top10": shap_mean.head(10).round(3).to_dict()},
                     indent=1))


if __name__ == "__main__":
    main()

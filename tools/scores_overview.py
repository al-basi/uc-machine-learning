"""Write experiments/MODELS_AND_SCORES.md: the candidate models, every Kaggle submission and every experiment with its
scores, from experiments/registry.csv, experiments/SUBMISSIONS.md and the metrics.json of the NN blends.

    python tools/scores_overview.py
"""
import datetime as dt
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "experiments"

# The two hand-in notebooks and the blends with the unit NN (the blends are not in registry.csv)
CANDIDATES = [
    dict(exp="E0147", what="LightGBM + two-stage LightGBM (logit average)", notebook="Short_notebook_1 (CPU)",
         run="IDUN 4 cpu / 32 GB: 100 min, 15.4 GB"),
    dict(exp="E0151", what="XGBoost + two-stage XGBoost (logit average)", notebook="old Short_notebook_2 (CPU)",
         run="IDUN 4 cpu / 32 GB: 88 min, 16.5 GB"),
    dict(exp="E0210", what="0.9 x E0147 + 0.1 x unit NN E0203 (3 seeds)", notebook="experiments/E0210_blend_147_nn203/Short_notebook_w10.ipynb (NN on GPU)",
         run="IDUN H100 + 4 cpu / 32 GB: 117 min, 15.8 GB, Spearman 0.99999"),
    dict(exp="E0210b", what="0.8 x E0147 + 0.2 x unit NN E0203 (3 seeds)", notebook="experiments/E0210_blend_147_nn203/Short_notebook_w20.ipynb (NN on GPU)",
         run="IDUN H100 + 4 cpu / 32 GB: 110 min, 15.8 GB, Spearman 0.99994"),
    dict(exp="E0211", what="0.9 x E0147 + 0.1 x unit NN E0202 (2 seeds)", notebook="CPU version (reserve)",
         run="IDUN 4 cpu / 32 GB: 493 min, 15.7 GB, Spearman 0.99966 vs the reference"),
    dict(exp="E0212", what="0.9 x E0147 + 0.1 x unit NN E0204 (1 seed)", notebook="Short_notebook_2 (NN on GPU)",
         run="IDUN A100 + 4 cpu / 32 GB: 114 min, 15.8 GB"),
    dict(exp="E0221", what="LightGBM + two-stage LightGBM with the LP that prices dumped water (E0213 + E0214)",
         notebook="experiments/E0221_blend_213_214/Short_notebook.ipynb", run="IDUN 4 cpu / 32 GB: 100 min, 15.4 GB, Spearman 0.99949"),
    dict(exp="E0224", what="E0221 with head losses per started unit in LP and MILP, MILP schedule as features (E0219 + E0220)",
         notebook="experiments/E0224_blend_219_220/Short_notebook.ipynb",
         run="IDUN 4 cpu / 32 GB: 196 min, 15.75 GB, Spearman 0.99947, notebook output public 0.99563"),
    dict(exp="E0226", what="E0224 with convex PQ curves and the feeding tunnel in the MILP, tunnel loss in the LP (E0222 + E0223)",
         notebook="experiments/E0226_blend_222_223/Short_notebook.ipynb",
         run="IDUN 4 cpu / 32 GB: 286 min, 15.75 GB, Spearman 0.99939, notebook output public 0.99599"),
    dict(exp="E0235", what="E0226 with the MILP solved without a time limit (E0232 + E0233)",
         notebook="experiments/E0235_blend_232_233/Short_notebook.ipynb",
         run="IDUN 4 cpu / 32 GB: 520 min, 15.7 GB, notebook output public 0.99599; 787 min on the old node"),
    dict(exp="E0246", what="E0235 with the LP and MILP result of every plant on every row, price statistics for the plain model (E0242 + E0241)",
         notebook="experiments/E0246_blend_242_241/Short_notebook.ipynb",
         run="IDUN 4 cpu / 32 GB: 524 min, 19.6 GB, Spearman 1.0, notebook output public 0.99610; 823 min on the old node"),
    dict(exp="E0265", what="E0242 + E0244: both with the result of every plant and the price statistics",
         notebook="experiments/E0265_blend_242_244/Short_notebook.ipynb",
         run="IDUN 4 cpu / 32 GB: 557 min, 20.2 GB, Spearman 1.0, notebook output public 0.99612"),
    dict(exp="E0272", what="LightGBM + two-stage XGBoost with lpz, constr2 and pk (E0266 + E0270)", notebook="experiments/E0272_blend_266_270/Short_notebook.ipynb",
         run="IDUN 4 cpu / 32 GB: 522 min, 32.4 GB, Spearman 0.99937, notebook output public 0.99618; 835 min on the old node; difference to the pipeline file not explained yet"),
    dict(exp="E0276", what="E0272 with the unit NN E0247 at weight 0.1 (needs a GPU)", notebook="experiments/E0276_blend_266_270_nn247/Short_notebook.ipynb",
         run="IDUN H100 + 4 cpu / 32 GB: 564 min, 30.9 GB, Spearman 0.99944, run a and b identical; notebook output not submitted yet"),
]
# dev years / holdout of blends without metrics.json (from experiments/E0210_blend_147_nn203/notes.md)
MANUAL = {"E0210": dict(y2019=0.99039, y2020=0.98584, y2021=0.99027, dev=0.98883, holdout=0.99025),
          "E0210b": dict(y2019=0.99041, y2020=0.98622, y2021=0.98999, dev=0.98887, holdout=0.99028)}


def submissions():
    rows = []
    for line in (EXP / "SUBMISSIONS.md").read_text(encoding="utf-8").splitlines():
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if len(c) >= 7 and c[1].startswith("E0"):
            rows.append(dict(date=c[0], exp=c[1], commit=c[2], cv=c[3], holdout=c[4], public=c[5], note=c[6]))
    return rows


def scores(exp, reg):
    if exp in MANUAL:
        return MANUAL[exp]
    d = sorted(EXP.glob(f"{exp}_*"))
    m = json.loads((d[0] / "metrics.json").read_text()) if d and (d[0] / "metrics.json").exists() else {}
    if "dev_mean" in m:            # NN blends (tools/scratch/blend_scores.py)
        f = m["folds"]
        return dict(y2019=f["2019"]["blend"], y2020=f["2020"]["blend"], y2021=f["2021"]["blend"],
                    dev=m["dev_mean"]["blend"], holdout=f["2022"]["blend"])
    if all("plain_avg" in m.get("folds", {}).get(y, {}) for y in ("2019", "2020", "2021")):   # tree blends
        f = m["folds"]
        dev = sum(f[y]["plain_avg"] for y in ("2019", "2020", "2021")) / 3
        return dict(y2019=f["2019"]["plain_avg"], y2020=f["2020"]["plain_avg"], y2021=f["2021"]["plain_avg"], dev=dev,
                    holdout=reg.loc[exp].holdout_2022)
    if exp in reg.index:
        r = reg.loc[exp]
        return dict(y2019=r.cv_2019, y2020=r.cv_2020, y2021=r.cv_2021, dev=r.cv_mean, holdout=r.holdout_2022)
    return {}


def f5(x):
    try:
        return f"{float(x):.5f}" if pd.notna(x) and str(x) != "" else ""
    except ValueError:
        return str(x)


def main():
    reg = pd.read_csv(EXP / "registry.csv").set_index("exp_id")
    subs = submissions()
    public = {}
    for s in subs:
        public.setdefault(s["exp"], s["public"])      # first submission of an experiment: the reference file
    out = [f"# Models and scores\n",
           f"Generated by `tools/scores_overview.py` on {dt.datetime.now():%Y-%m-%d %H:%M}. Metric: micro ROC AUC over all "
           "14 x 168 cells. Dev = purged year folds 2019 / 2020 / 2021 (mean of the three years), holdout = 2022 "
           "(trained on the dev years), public = Kaggle public leaderboard. Models are chosen on dev + holdout, never on "
           "public.\n",
           "## Candidates and hand-in notebooks\n",
           "Scores of the averaged prediction (all seeds and members averaged first, then scored). The tables further "
           "down use the registry, where dev is the mean of the per-seed scores, so a blend can show slightly lower "
           "there.\n",
           "| exp | model | 2019 | 2020 | 2021 | dev | holdout 2022 | public | notebook | verified run |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for c in CANDIDATES:
        s = scores(c["exp"], reg)
        out.append(f"| {c['exp']} | {c['what']} | {f5(s.get('y2019'))} | {f5(s.get('y2020'))} | {f5(s.get('y2021'))} | "
                   f"{f5(s.get('dev'))} | {f5(s.get('holdout'))} | {public.get(c['exp'], '')} | {c['notebook']} | {c['run']} |")

    out += ["\n## Best experiment per model family\n",
            "| family | exp | dev | holdout 2022 | public | change |", "|---|---|---|---|---|---|"]
    r = reg.reset_index()
    r = r[pd.to_numeric(r.cv_mean, errors="coerce").notna()]
    for fam, g in r.groupby("model_family"):
        b = g.loc[pd.to_numeric(g.cv_mean).idxmax()]
        out.append(f"| {fam} | {b.exp_id} | {f5(b.cv_mean)} | {f5(b.holdout_2022)} | {f5(b.public_lb)} | "
                   f"{str(b.change).replace('|', '/')} |")

    out += ["\n## All Kaggle submissions\n", "| date | exp | commit | dev | holdout 2022 | public | note |",
            "|---|---|---|---|---|---|---|"]
    for s in subs:
        out.append(f"| {s['date']} | {s['exp']} | {s['commit']} | {s['cv']} | {s['holdout']} | {s['public']} | "
                   f"{s['note']} |")

    out += ["\n## All experiments\n",
            "| exp | parent | family | change | 2019 | 2020 | 2021 | dev | seed std | holdout 2022 | public | status |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for e, x in reg.sort_index().iterrows():
        change = str(x.change).replace("|", "/").replace("\n", " ")
        out.append(f"| {e} | {x.parent_id if pd.notna(x.parent_id) else ''} | {x.model_family} | {change} | "
                   f"{f5(x.cv_2019)} | {f5(x.cv_2020)} | {f5(x.cv_2021)} | {f5(x.cv_mean)} | {f5(x.seed_std)} | "
                   f"{f5(x.holdout_2022)} | {f5(x.public_lb)} | {x.status if pd.notna(x.status) else ''} |")
    (EXP / "MODELS_AND_SCORES.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("wrote", EXP / "MODELS_AND_SCORES.md", len(reg), "experiments,", len(subs), "submissions")


if __name__ == "__main__":
    main()

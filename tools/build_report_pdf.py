"""Build report/Report.pdf from report/Report.md and the figures in report/figures.

    python tools/build_report_pdf.py --figures    # redraw the figures, then build
    python tools/build_report_pdf.py              # build from the figures already drawn

The text is plain Markdown with three additions: ![caption](figures/x.png) becomes a numbered figure, [[fig:x]] is
replaced by "Figure n" of that figure, and {{runs}} is the run-time table read from the verify files of the two short
notebooks. The PDF is printed with headless Chrome, so no code ends up in the report.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report"
FIG = OUT / "figures"
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
FINALS = {"Short_notebook_1": "E0274_blend_266_267", "Short_notebook_2": "E0298_blend_294_297"}
SKIP_RUNS = set()
# runs on the team's laptop (no verify file; memory sampled once per minute)
OTHER_RUNS = ["| Short_notebook_1 | laptop | 32 GB | 4.9 h | 16.7 GB* | same public score |",
              "| Short_notebook_2 | laptop | 32 GB | 2.9 h | 21.7 GB* | same public score |"]
MEMBERS = {"E0274": ("E0266_lgbm_lpz_constr2_pk", "E0267_level_lpz_constr2_pk"),
           "E0246": ("E0242_lgbm_xplant_extra", "E0241_level_xplant")}
UNITS = ["Hogga_G1", "Tokke_G1", "Tokke_G2", "Tokke_G3", "Tokke_G4", "Lio_G1", "Byrte_G1",
         "Vinje_G1", "Vinje_G2", "Vinje_G3", "Haukeli_G1", "Songa_G1", "Kjela_G1", "Vesle Kjela_G1"]
HOURS = 168
INTERPRET = ROOT / "experiments/E0266_lgbm_lpz_constr2_pk/interpret"
GROUP_NAMES = {"base": "base", "wv_all": "wv_all", "econ": "econ", "constraints": "constraints", "mix": "mix",
               "mix_econ": "mix (runs)", "sys": "sys", "sys_econ": "sys (runs)", "sys_econ_hv": "syshv (runs)",
               "vol_all": "storage", "inflow_all": "inflow", "price_shape": "price shape", "lpt": "LP (lpt)",
               "milpqn": "MILP (milpqn)", "xplant": "xplant", "extra": "extra", "lpz": "lpz", "constr2": "constr2",
               "pk": "pk"}
PHYSICS = {"lpt", "milpqn", "xplant", "lpz"}


# ---------------------------------------------------------------- figures
def figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from sklearn.metrics import roc_auc_score

    plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 200, "axes.grid": True, "grid.alpha": 0.3,
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
    FIG.mkdir(parents=True, exist_ok=True)
    stats = {}

    def save(fig, name):
        fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
        plt.close(fig)
        print("figure", name)

    def heatmap(ax, table, title, cmap, vmin, vmax, fmt):
        im = ax.imshow(table.values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(table.shape[1]), table.columns, rotation=40, ha="right")
        ax.set_yticks(range(table.shape[0]), table.index)
        ax.grid(False)
        for i in range(table.shape[0]):
            for j in range(table.shape[1]):
                value = table.values[i, j]
                r, g, b, _ = im.cmap(im.norm(value))
                ax.text(j, i, fmt.format(value), ha="center", va="center", fontsize=6.5,
                        color="white" if 0.3 * r + 0.6 * g + 0.1 * b < 0.5 else "black")
        ax.set_title(title)
        plt.colorbar(im, ax=ax, fraction=0.035)

    # The river system, simplified from data/extended/Tokke_Vinje_topology.yaml
    pos = {"Kjelavatn": (0, 6), "Foersvatn": (0, 4.8), "Hyljelihyl": (0, 3.6), "Venemo": (1.2, 3.0),
           "Songavatn": (2.6, 4.8), "Totak": (2.6, 3.6), "Vaamarvatn": (2.6, 2.4), "Vatjern": (4.4, 2.4),
           "Vinjevatn": (3.5, 1.2), "Botnedalsvatn": (6.2, 2.4), "Byrtevatn": (6.2, 1.2), "Bandak": (4.8, 0.0),
           "sea": (4.8, -1.2)}
    # (from, to, plant, label side)
    plants = [("Kjelavatn", "Foersvatn", "Vesle Kjela (1)", "r"), ("Foersvatn", "Hyljelihyl", "Kjela (1)", "r"),
              ("Songavatn", "Totak", "Songa (1)", "r"), ("Vaamarvatn", "Vinjevatn", "Vinje (3)", "l"),
              ("Vatjern", "Vinjevatn", "Haukeli (1)", "r"), ("Vinjevatn", "Bandak", "Tokke (4)", "l"),
              ("Botnedalsvatn", "Byrtevatn", "Byrte (1)", "r"), ("Byrtevatn", "Bandak", "Lio (1)", "r"),
              ("Bandak", "sea", "Hogga (1)", "r")]
    links = [("Hyljelihyl", "Venemo", "river"), ("Venemo", "Totak", "tunnel"), ("Totak", "Vaamarvatn", "tunnel")]
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    ax.axis("off")
    for a, b, name, side in plants:
        (x0, y0), (x1, y1) = pos[a], pos[b]
        ax.annotate("", (x1, y1 + 0.22), (x0, y0 - 0.22),
                    arrowprops={"arrowstyle": "-|>", "color": "#b5442c", "lw": 2.2, "mutation_scale": 14})
        dx = 0.18 if side == "r" else -0.18
        ax.text((x0 + x1) / 2 + dx, (y0 + y1) / 2 + 0.08, name, color="#b5442c", fontsize=9, fontweight="bold",
                va="center", ha="left" if side == "r" else "right")
    for a, b, kind in links:
        (x0, y0), (x1, y1) = pos[a], pos[b]
        ax.annotate("", (x1, y1 + 0.2), (x0, y0 - 0.2),
                    arrowprops={"arrowstyle": "-|>", "color": "#4a6f8a", "lw": 1.3,
                                "ls": "--" if kind == "river" else ":"})
        ax.text((x0 + x1) / 2 + 0.1, (y0 + y1) / 2 + (0.18 if x0 != x1 else 0), kind, color="#4a6f8a", fontsize=7.5,
                style="italic", ha="center" if x0 != x1 else "left")
    for name, (x, y) in pos.items():
        ax.text(x, y, name, ha="center", va="center", fontsize=8.5,
                bbox={"boxstyle": "round,pad=0.35", "fc": "#dcebf5" if name != "sea" else "white",
                      "ec": "#4a6f8a", "lw": 1})
    ax.set_xlim(-0.8, 7.2)
    ax.set_ylim(-1.6, 6.5)
    ax.set_title("The Tokke-Vinje river system, simplified (water flows downwards)")
    ax.text(-0.8, -1.55, "Blue boxes: reservoirs.  Red arrows: power plants (number of units).  "
            "Spill and bypass rivers are left out.", fontsize=7.5, color="#555555")
    save(fig, "system")

    # Validation design
    fig, ax = plt.subplots(figsize=(9, 2.3))
    # the last column is the Kaggle test period (public and private leaderboard), drawn as one block
    years = list(range(2015, 2024))
    rows = [("fold 2019", {2019: "val"}), ("fold 2020", {2020: "val"}), ("fold 2021", {2021: "val"}),
            ("holdout", {2022: "hold"}), ("final model", {2023: "test"})]
    colours = {"train": "#9ec5e0", "val": "#f0a35e", "hold": "#c0504d", "test": "#5f5f5f", "unused": "white"}
    for i, (name, special) in enumerate(rows):
        for y in years:
            if name == "final model":
                kind = special.get(y, "train" if y <= 2022 else "unused")
            elif y == 2022 and name != "holdout":
                kind = "unused"
            elif y >= 2023:
                kind = "unused"
            else:
                kind = special.get(y, "train")
            ax.add_patch(plt.Rectangle((y, -i - 0.4), 0.95, 0.8, color=colours[kind], ec="#999999", lw=0.5))
    ax.set_yticks([-i for i in range(len(rows))], [r[0] for r in rows])
    ax.set_xticks([y + 0.475 for y in years], years[:-1] + ["Kaggle test"])
    ax.set_xlim(2015, 2024)
    ax.set_ylim(-len(rows) + 0.4, 0.6)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colours[k]) for k in ("train", "val", "hold", "test")]
    ax.legend(handles, ["train", "validate", "holdout (final check)", "Kaggle test (public and private)"],
              ncol=4, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, 1.32), frameon=False)
    save(fig, "validation")

    # Data for the rest
    labels = pd.read_csv(ROOT / "data/kernel/Unit_commitment_decisions.csv")
    labels["starttime"] = pd.to_datetime(labels["starttime"], utc=True)
    label_cols = [c for c in labels.columns if c.startswith("result_committed_")]
    Y = labels[label_cols].to_numpy(np.int8).reshape(len(labels), len(UNITS), HOURS)
    start = pd.DatetimeIndex(labels["starttime"])
    year = start.year.to_numpy()
    groups = pd.read_csv(INTERPRET / "feature_groups.csv", index_col=0)["group"]
    group_order = list(dict.fromkeys(groups))

    # Single-feature AUC
    sample = pd.read_parquet(INTERPRET / "feature_sample.parquet")
    single = {}
    for f in groups.index:
        if sample[f].nunique() > 1:
            auc = roc_auc_score(sample["y"], sample[f].fillna(sample[f].median()))
            single[f] = max(auc, 1 - auc)
    single = pd.Series(single).sort_values(ascending=False)
    colour = dict(zip(group_order, plt.cm.tab20(np.linspace(0, 1, len(group_order)))))
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.2), gridspec_kw={"width_ratios": [1.4, 1]})
    top = single.head(25)[::-1]
    axes[0].barh(top.index, top.values, color=[colour[groups[f]] for f in top.index])
    axes[0].set_title("25 strongest single features (colour = group)")
    best = single.groupby(groups.reindex(single.index)).max().reindex(group_order)[::-1]
    axes[1].barh([GROUP_NAMES[g] for g in best.index], best.values, color=[colour[g] for g in best.index])
    axes[1].set_title("Strongest feature in each group")
    for ax in axes:
        ax.set_xlim(0.5, 1)
        ax.set_xlabel("AUC of the feature on its own")
        ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    save(fig, "single_auc")
    stats["single_auc_top"] = single.head(10).round(4).to_dict()
    stats["single_auc_raw"] = single.reindex(["price", "wve_in", "vol_in_frac", "inflow_in_wk", "p_minus_wve"]).round(3).to_dict()
    stats["single_auc_best_group"] = best.round(3).to_dict()

    # Correlation between key features
    key = ["price", "wve_in", "p_minus_wve", "p_rank_wk", "in_roll13", "in_run_value", "p_minus_wve_out", "mix60_m",
           "sys_tv65_m", "lpt_m", "lpt_shadow", "lpt_pf", "lpt_run_value", "milpqn_u", "milpqn_u_wk", "xp_milpw_Tokke",
           "xp_lp_Vinje", "lpz_m_rank", "lpz_wv", "pk_Tokke", "topk_lp", "p_q50", "vol_in_frac", "inflow_in_wk"]
    key = [k for k in key if k in sample]
    corr = sample[key].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(11, 9))
    heatmap(ax, corr, "Spearman correlation between key features", "RdBu_r", -1, 1, "{:.2f}")
    fig.tight_layout()
    save(fig, "correlation")
    stats["corr"] = {f"{a}~{b}": round(float(corr.loc[a, b]), 2) for a, b in
                     [("price", "p_minus_wve"), ("price", "wve_in"), ("lpt_m", "p_minus_wve"), ("milpqn_u", "lpt_m"),
                      ("milpqn_u", "p_minus_wve"), ("lpz_wv", "wve_in"), ("lpz_m_rank", "lpt_m"), ("p_q50", "price"),
                      ("xp_milpw_Tokke", "milpqn_u_wk")] if a in corr and b in corr}

    # Feature selection, validation AUC after each kept step (LightGBM, same settings)
    steps = pd.Series({"base\n(18)": 0.9159, "+ wv_all": 0.9720, "+ econ": 0.9767, "+ con-\nstraints": 0.9786,
                       "+ mix /\nsys": 0.9811, "+ storage,\ninflow,\nprice shape": 0.9830, "+ first LP\n(lpm)": 0.9874,
                       "corr. 1\n(lpv)": 0.9906, "+ MILP\n(milpv)": 0.9910, "corr. 2\n(lpl, milpl)": 0.9927,
                       "corr. 3\n(lpt, milpq)": 0.9933, "MILP without\ntime limit\n(milpqn)": 0.99331,
                       "+ xplant": 0.99355, "+ extra": 0.99365, "+ lpz, constr2,\npk": 0.99392})
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.1), gridspec_kw={"width_ratios": [1.5, 1]})
    for ax, part in ((axes[0], steps.iloc[:11]), (axes[1], steps.iloc[10:])):
        ax.plot(part.index, part.values, "o-", color="#2c6e9e")
        for x, y in part.items():
            ax.annotate(f"{y:.4f}" if y < 0.993 else f"{y:.5f}", (x, y), xytext=(0, 7), textcoords="offset points",
                        ha="center", fontsize=7.5)
        ax.tick_params(axis="x", labelsize=7.5)
        ax.set_ylabel("validation AUC (2019-2021)")
    axes[0].set_ylim(0.91, 1.0)
    axes[0].set_title("Steps 1-11: from simple margins to the LP and MILP")
    axes[1].set_ylim(0.9930, 0.9942)
    axes[1].set_title("Steps 11-15, zoomed in (one seed)")
    fig.tight_layout()
    save(fig, "selection")

    # Out-of-fold predictions of both finals
    def member_logit(folder, part):
        d = pd.read_parquet(ROOT / f"experiments/{folder}/artifacts/{part}.parquet")
        p = np.clip(d[label_cols].to_numpy().reshape(len(d), 14, HOURS), 1e-6, 1 - 1e-6)
        return d["Run No"].to_numpy(), np.log(p / (1 - p))

    case_of_run = pd.Series(np.arange(len(labels)), index=labels["Run No"].to_numpy())
    final = {}
    for exp, (a, b) in MEMBERS.items():
        out = {}
        for part in ("oof", "holdout_pred"):
            ra, la = member_logit(a, part)
            rb, lb = member_logit(b, part)
            assert (ra == rb).all()
            out[part] = (case_of_run.loc[ra].to_numpy(), (la + lb) / 2)
        final[exp] = out
    rows, logit = final["E0274"]["oof"]
    y, yr = Y[rows], year[rows]
    oof_years = [2019, 2020, 2021]
    unit_auc = pd.DataFrame({a: [roc_auc_score(y[yr == a, u].ravel(), logit[yr == a, u].ravel()) for u in range(14)]
                             for a in oof_years}, index=UNITS)
    hrows, hlogit = final["E0274"]["holdout_pred"]
    unit_auc[2022] = [roc_auc_score(Y[hrows, u].ravel(), hlogit[:, u].ravel()) for u in range(14)]
    month = start[rows].strftime("%Y-%m").to_numpy()
    month_auc = pd.Series({m: roc_auc_score(y[month == m].ravel(), logit[month == m].ravel()) for m in np.unique(month)})
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1, 1.5]})
    heatmap(axes[0], unit_auc.rename(columns={2022: "2022\n(holdout)"}), "AUC per unit and year (Short_notebook_1)",
            "RdYlGn", 0.95, 1, "{:.3f}")
    axes[1].bar(month_auc.index, month_auc.values, color=["#c0504d" if v < 0.985 else "#9a9a9a" for v in month_auc.values])
    axes[1].set_ylim(0.96, 1)
    axes[1].set_ylabel("AUC")
    axes[1].set_title("AUC per month, validation years (red = below 0.985)")
    axes[1].tick_params(axis="x", labelrotation=90, labelsize=6.5)
    fig.tight_layout()
    save(fig, "errors")
    stats["unit_auc"] = unit_auc.round(4).to_dict()
    stats["month_auc_low"] = month_auc.sort_values().head(6).round(4).to_dict()

    def shifted_auc(rows, logit):
        """AUC if the true weekly share of ON hours of each unit were known (shift each unit-week to match it)."""
        level = Y[rows].mean(2)
        lo, hi = np.full(level.shape, -30.0), np.full(level.shape, 30.0)
        for _ in range(40):
            mid = (lo + hi) / 2
            high = (1 / (1 + np.exp(-(logit + mid[:, :, None])))).mean(2) > level
            hi, lo = np.where(high, mid, hi), np.where(high, lo, mid)
        return logit + ((lo + hi) / 2)[:, :, None]

    for exp in MEMBERS:
        r, lg = final[exp]["oof"]
        hr, hl = final[exp]["holdout_pred"]
        yy, yyr = Y[r], year[r]
        sh = shifted_auc(r, lg)
        p = 1 / (1 + np.exp(-lg))
        stats[exp] = {
            "auc": {str(a): round(roc_auc_score(yy[yyr == a].ravel(), lg[yyr == a].ravel()), 5) for a in oof_years},
            "auc_true_level": {str(a): round(roc_auc_score(yy[yyr == a].ravel(), sh[yyr == a].ravel()), 4) for a in oof_years},
            "holdout": round(roc_auc_score(Y[hr].ravel(), hl.ravel()), 5),
            "level_rmse": pd.Series(np.sqrt(((p.mean(2) - yy.mean(2)) ** 2).mean(0)), index=UNITS).round(3)
                            .sort_values(ascending=False).to_dict()}
    m = np.array([s[:4] + s[5:7] for s in month])
    price = pd.read_csv(ROOT / "data/kernel/Historical_day_ahead_price_2015_2025.csv", index_col=0, parse_dates=True).iloc[:, 0]
    monthly = price.resample("MS").mean()
    stats["price_month"] = {k: round(float(monthly[pd.Timestamp(k + "-01", tz=monthly.index.tz)]), 2)
                            for k in ("2020-06", "2020-07", "2020-11")}

    # Experiment log
    reg = pd.read_csv(ROOT / "experiments/registry.csv", dtype=str).fillna("")
    reg["number"] = reg.exp_id.str[1:].str.extract(r"(\d+)")[0].astype(float)
    reg["cv_mean"] = pd.to_numeric(reg.cv_mean, errors="coerce")
    scored = reg.dropna(subset=["cv_mean", "number"])
    scored = scored[scored.cv_mean > 0.5]
    overfit = scored.status.str.contains("overfit")
    nn = scored.model_family.isin(["seqnn", "unitnn"])
    best = scored[~nn].set_index("number").cv_mean.cummax()
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.scatter(scored.number[~overfit & ~nn], scored.cv_mean[~overfit & ~nn], s=9, c="#9a9a9a", label="tree model or blend")
    ax.scatter(scored.number[nn], scored.cv_mean[nn], s=12, c="#7a5ea8", marker="s", label="neural network")
    ax.scatter(scored.number[overfit], scored.cv_mean[overfit], s=14, c="#c0504d", label="overfit (2022 holdout dropped)")
    ax.step(best.index, best.values, where="post", color="#3b8c4a", label="best so far")
    ax.set_ylim(0.95, 0.996)
    ax.set_xlabel("experiment number (in the order we ran them)")
    ax.set_ylabel("validation AUC")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    save(fig, "progress")
    stats["n_experiments"] = int(len(reg))
    stats["n_scored"] = int(len(scored))

    # SHAP and the price shift, from tools/interpret.py E0266
    if (INTERPRET / "shap_mean.csv").exists():
        shap = pd.read_csv(INTERPRET / "shap_mean.csv", index_col=0).iloc[:, 0].sort_values(ascending=False)
        share = pd.read_csv(INTERPRET / "shap_groups.csv", index_col=0).iloc[:, 0].sort_values()
        fig, axes = plt.subplots(1, 2, figsize=(13, 6), gridspec_kw={"width_ratios": [1.3, 1]})
        top = shap.head(25)[::-1]
        axes[0].barh(top.index, top.values, color=["#3b8c4a" if groups.get(f) in PHYSICS else "#2c6e9e" for f in top.index])
        axes[0].set_xlabel("mean |SHAP| (log-odds)")
        axes[0].set_title("Top 25 features (green = built from the LP or MILP)")
        axes[1].barh([GROUP_NAMES.get(g, g) for g in share.index], 100 * share.values,
                     color=["#3b8c4a" if g in PHYSICS else "#9a9a9a" for g in share.index])
        axes[1].set_xlabel("share of the total |SHAP| (%)")
        axes[1].set_title("Importance per feature group")
        for ax in axes:
            ax.tick_params(axis="y", labelsize=8)
        fig.tight_layout()
        save(fig, "shap")
        stats["shap_top"] = shap.head(15).round(4).to_dict()
        stats["shap_groups"] = (100 * share.sort_values(ascending=False)).round(1).to_dict()
        unit = pd.read_csv(INTERPRET / "shap_unit.csv", index_col=0).drop(index="unit_id", errors="ignore")
        stats["shap_unit_top3"] = {u: list(unit[u].nlargest(3).index) for u in unit.columns}
    if (INTERPRET / "price_shift.csv").exists():
        ps = pd.read_csv(INTERPRET / "price_shift.csv")
        fig, ax = plt.subplots(figsize=(9, 4.6))
        for k, (u, d) in enumerate(ps.groupby("unit", sort=False)):
            ax.plot(d["shift"], d.p_on, label=u, color=plt.cm.tab20(k / 14),
                    ls="--" if u.endswith(("G2", "G3", "G4")) else "-")
        ax.set_xlabel("constant added to every hourly price (EUR/MWh); all features rebuilt, LP and MILP solved again")
        ax.set_ylabel("mean predicted P(ON)")
        ax.set_title("What-if: how the predictions follow the price level")
        ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
        fig.tight_layout()
        save(fig, "price_shift")
        stats["price_shift"] = ps.pivot_table(index="unit", columns="shift", values="p_on").round(3).to_dict(orient="index")
        pdp = INTERPRET / "pdp.csv"
        if pdp.exists():
            d = pd.read_csv(pdp)
            stats["pdp_range"] = {f: d[d.feature == f].groupby("unit").p_on.agg(lambda p: p.max() - p.min()).round(3).to_dict()
                                  for f in d.feature.unique()}
    (FIG / "stats.json").write_text(json.dumps(stats, indent=1, default=str), encoding="utf8")
    print("wrote", FIG / "stats.json")


# ---------------------------------------------------------------- tables filled in from files
def runs_table():
    rows = ["| notebook | machine | RAM limit | run time | peak memory | output |", "|---|---|---|---|---|---|"]
    nodes = {r.split(",")[0]: r for r in (ROOT / "experiments/idun_nodes.csv").read_text().splitlines()[1:]}
    for nb, folder in FINALS.items():
        for f in sorted((ROOT / "experiments" / folder).glob("verify*.json")):
            v = json.loads(f.read_text(encoding="utf8"))
            if v.get("returncode") != 0 or "_fp32" in f.name or "_v100" in f.name or f"{folder}/{f.name}" in SKIP_RUNS:
                continue
            node = re.search(r"(idun-\d+-\d+)", v.get("machine", ""))
            tags = nodes.get(node.group(1), "") if node else ""
            if "gpu" in tags or "a100" in tags or "h100" in tags:
                continue
            if "pe630" in tags:   # the 2016 servers are slower than a normal PC; not part of the hand-in
                continue
            kind = "IDUN, 2021 server"
            mb = re.search(r"(\d+) MB", v.get("machine", ""))
            limit = f"{int(mb.group(1)) / 1024:.0f} GB" if mb else "32 GB"
            same = "same as pipeline" if v["spearman"] > 0.9999999 else f"Spearman {v['spearman']:.4f}"
            rows.append(f"| {nb} | {kind} | {limit} | {v['wall_min'] / 60:.1f} h | {v['peak_ram_gb']:.1f} GB | {same} |")
        rows += [r for r in OTHER_RUNS if r.startswith(f"| {nb} |")]
    return "\n".join(rows)


# ---------------------------------------------------------------- HTML and PDF
CSS = """
@page { size: A4; margin: 17mm 16mm 18mm 16mm;
        @bottom-center { content: counter(page) " / " counter(pages); font: 8.5pt 'Segoe UI', sans-serif; color: #777; } }
html { font-family: Cambria, Georgia, serif; font-size: 10.4pt; line-height: 1.45; color: #1d1d1d; }
body { margin: 0; }
h1, h2, h3, h4 { font-family: 'Segoe UI', 'Helvetica Neue', Arial, sans-serif; color: #17324d; line-height: 1.25; }
h1 { font-size: 21pt; margin: 0 0 4pt 0; }
h2 { font-size: 14.5pt; margin: 20pt 0 6pt 0; padding-bottom: 3pt; border-bottom: 1.5px solid #c9d6e2; break-after: avoid; }
h2.newpage { break-before: page; margin-top: 0; }
h3 { font-size: 11.6pt; margin: 14pt 0 4pt 0; break-after: avoid; }
h4 { font-size: 10.4pt; margin: 10pt 0 3pt 0; break-after: avoid; }
p { margin: 0 0 6.5pt 0; text-align: left; }
ul, ol { margin: 0 0 7pt 0; padding-left: 18pt; }
li { margin-bottom: 2pt; }
code { font-family: Consolas, 'Courier New', monospace; font-size: 8.9pt; background: #f1f4f7; padding: 0 2px; border-radius: 2px; }
table { border-collapse: collapse; margin: 4pt 0 10pt 0; font-size: 8.8pt; line-height: 1.3; break-inside: avoid; width: auto; }
th { background: #e6edf4; font-family: 'Segoe UI', Arial, sans-serif; font-weight: 600; text-align: left; }
th, td { border: 1px solid #c9d3dc; padding: 2.5pt 5pt; vertical-align: top; }
tr:nth-child(even) td { background: #fafbfc; }
figure { margin: 6pt 0 12pt 0; break-inside: avoid; text-align: center; }
figure img { max-width: 100%; max-height: 118mm; }
figure.small img { max-width: 72%; }
figcaption { font-size: 8.8pt; color: #444; text-align: left; margin-top: 3pt; }
figcaption b { color: #17324d; }
.box { border-left: 3px solid #2c6e9e; background: #f3f7fa; padding: 6pt 9pt; margin: 6pt 0 10pt 0; break-inside: avoid; }
.box p:last-child { margin-bottom: 0; }
.subtitle { font-family: 'Segoe UI', Arial, sans-serif; color: #4a6f8a; font-size: 11pt; margin-bottom: 10pt; }
.toc { columns: 2; font-size: 9.6pt; }
.toc ol { margin: 0; }
"""


def build():
    import mistune
    text = (OUT / "Report.md").read_text(encoding="utf8")
    text = text.replace("{{runs}}", runs_table())
    stats = json.loads((FIG / "stats.json").read_text(encoding="utf8"))
    text = text.replace("{{n_experiments}}", str(stats["n_experiments"]))
    names = re.findall(r"!\[[^\]]*\]\(figures/([\w-]+)\.png\)", text)
    number = {n: i + 1 for i, n in enumerate(dict.fromkeys(names))}
    missing = [n for n in number if not (FIG / f"{n}.png").exists()]
    if missing:
        print("missing figures:", missing)
    text = re.sub(r"\[\[fig:([\w-]+)\]\]", lambda m: f"Figure {number[m.group(1)]}", text)
    md = mistune.create_markdown(escape=False, plugins=["table", "strikethrough"])
    html = md(text)

    html = re.sub(r'<p><img src="figures/([\w-]+)\.png" alt="([^"]*)"\s*/?></p>',
                  lambda m: f'<figure><img src="figures/{m.group(1)}.png"><figcaption><b>Figure {number[m.group(1)]}.</b> '
                            f'{m.group(2)}</figcaption></figure>', html)
    html = html.replace("<h2>!", '<h2 class="newpage">')
    page = f'<!doctype html><html><head><meta charset="utf-8"><title>Report</title><style>{CSS}</style></head><body>{html}</body></html>'
    (OUT / "Report.html").write_text(page, encoding="utf8")
    pdf = OUT / "Report_html.pdf"   # the hand-in PDF is built by build_report_latex.py
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--allow-file-access-from-files",
                    f"--print-to-pdf={pdf}", (OUT / "Report.html").as_uri()], check=True, capture_output=True)
    print("wrote", pdf, f"({pdf.stat().st_size / 1e6:.1f} MB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures", action="store_true")
    ap.add_argument("--only-figures", action="store_true")
    a = ap.parse_args()
    if a.figures or a.only_figures:
        figures()
    if not a.only_figures:
        build()


if __name__ == "__main__":
    sys.exit(main())

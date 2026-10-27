"""Write experiments/<EXP>/notes.md from config.yaml + metrics.json and a verdict text.

    python tools/write_notes.py E0004 "kept: ..." [--audit "leakage audit text"]
"""
import argparse
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_id")
    ap.add_argument("verdict")
    ap.add_argument("--audit", default="")
    a = ap.parse_args()
    d = sorted((ROOT / "experiments").glob(f"{a.exp_id}_*"))[0]
    cfg = yaml.safe_load((d / "config.yaml").read_text())
    m = json.loads((d / "metrics.json").read_text())
    parent = cfg.get("parent_id")
    pm = None
    if parent:
        pd_ = sorted((ROOT / "experiments").glob(f"{parent}_*"))[0]
        if (pd_ / "metrics.json").exists():
            pm = json.loads((pd_ / "metrics.json").read_text())
    folds = " / ".join(f"{y} {v['auc_seed_mean']:.5f}" for y, v in m["folds"].items())
    lines = [f"# {a.exp_id} {d.name.split('_', 1)[1]}", "",
             f"**Hypothesis.** {cfg.get('hypothesis', '')}", "",
             f"**Change vs parent ({parent}).** {cfg.get('change', '')}", "",
             f"**Result.** dev CV {m['cv_mean']:.5f} ({folds}), seed std "
             f"{m['seed_std']:.5f}" if m.get("seed_std") is not None else f"**Result.** dev CV {m['cv_mean']:.5f} ({folds})"]
    if pm:
        diffs = {y: m["folds"][y]["auc_seed_mean"] - pm["folds"][y]["auc_seed_mean"] for y in m["folds"] if y in pm["folds"]}
        thr = max(0.0002, 2 * (pm.get("seed_std") or 0), 2 * (m.get("seed_std") or 0))
        lines[-1] += (f". Gain vs parent {m['cv_mean'] - pm['cv_mean']:+.5f} (per fold "
                      + ", ".join(f"{y} {v:+.5f}" for y, v in diffs.items())
                      + f"); noise threshold {thr:.5f}.")
    if "holdout_2022" in m:
        lines.append(f"Holdout 2022: {m['holdout_2022']:.5f}.")
    lines.append(f"Runtime {m['runtime_min']:.1f} min on {m.get('hardware', '?')}; {m.get('n_features', '?')} features; "
                 f"uses_future_volume = {str(cfg.get('uses_future_volume', False)).lower()}.")
    pu = m.get("per_unit_auc", {})
    if pu:
        lines += ["", "Per unit AUC (OOF, seed-averaged): " + ", ".join(f"{k} {v:.3f}" for k, v in pu.items())]
    for mode, what in (("case", "whole label blocks permuted between cases within each year (unit/hour "
                                 "structure kept; the unit x hour prior E0002 scores 0.593)"),
                       ("cell", "every label cell permuted within its year")):
        f = d / f"metrics_shuffle_{mode}.json"
        if f.exists():
            s = json.loads(f.read_text())
            lines += ["", f"**Label shuffle test ({mode}).** {what}: dev CV {s['cv_mean']:.5f} "
                          f"(folds {', '.join(f'{y} {v['auc_seed_mean']:.4f}' for y, v in s['folds'].items())})."]
    if a.audit:
        lines += ["", "**Leakage audit.** " + a.audit]
    lines += ["", f"**Status.** {a.verdict}", ""]
    (d / "notes.md").write_text("\n".join(lines), encoding="utf-8")
    print((d / "notes.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

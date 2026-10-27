"""Create experiments/<EXP>_<slug>/config.yaml from a parent config with one change.

    python tools/new_exp.py E0005 econ --parent E0004 --hyp "..." --change "..." \
        --set features.groups=[base,wv_all,econ] --set model.params.num_leaves=255
Values of --set are parsed as YAML.
"""
import argparse
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_id")
    ap.add_argument("slug")
    ap.add_argument("--parent", required=True)
    ap.add_argument("--hyp", required=True)
    ap.add_argument("--change", required=True)
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    parent = sorted((ROOT / "experiments").glob(f"{a.parent}_*"))[0]
    cfg = yaml.safe_load((parent / "config.yaml").read_text())
    cfg.update(exp_id=a.exp_id, parent_id=a.parent, hypothesis=a.hyp, change=a.change)
    for s in a.set:
        key, val = s.split("=", 1)
        d = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = yaml.safe_load(val)
    out = ROOT / "experiments" / f"{a.exp_id}_{a.slug}"
    out.mkdir(exist_ok=False)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, width=120))
    print("wrote", out / "config.yaml")


if __name__ == "__main__":
    main()

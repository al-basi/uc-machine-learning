"""Print experiments/registry.csv as a markdown table (for FINAL_REPORT.md).

    python tools/registry_table.py > table.md
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def main():
    r = pd.read_csv(ROOT / "experiments" / "registry.csv", dtype=str).fillna("")
    r = r.sort_values("exp_id")
    cols = ["exp_id", "parent_id", "model_family", "change", "cv_2019", "cv_2020", "cv_2021", "cv_mean", "seed_std",
            "holdout_2022", "public_lb", "uses_future_volume", "status", "notes"]
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for _, row in r.iterrows():
        cells = [str(row.get(c, "")).replace("|", "/").replace("\n", " ") for c in cols]
        print("| " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()

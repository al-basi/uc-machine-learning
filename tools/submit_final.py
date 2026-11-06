"""Submit the notebook output of a final candidate to Kaggle under a name that marks it as one we may select.

    python tools/submit_final.py E0274 _b [--dry-run]

File name on Kaggle: FINAL_<EXP>_nb<suffix>.csv. Description: FINAL CANDIDATE | <EXP> | notebook run <run> | <machine> | <time> | <memory> | sha.
Reads experiments/<EXP>_*/verify<suffix>.json and artifacts/submission_from_notebook<suffix>.csv, both written by verify_notebook.py.
"""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_submission_catalog as cat

COMPETITION = "machine-learning-task-tdt-4173-2026"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp")
    ap.add_argument("suffix")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    d = cat.exp_dir(a.exp)
    v = json.loads((d / f"verify{a.suffix}.json").read_text(encoding="utf8"))
    assert v["returncode"] == 0 and v["passed"], v
    src = d / "artifacts" / f"submission_from_notebook{a.suffix}.csv"
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    assert sha == v["sha256"], "the csv is not the file the verify run wrote"
    msg = (f"FINAL CANDIDATE | {a.exp} | notebook run {a.suffix.strip('_')} | {cat.machine(v)} | "
           f"{v['wall_min']:.0f} min | {v['peak_ram_gb']:.1f} GB | sha {sha[:12]}")
    with tempfile.TemporaryDirectory() as t:
        dst = Path(t) / f"FINAL_{a.exp}_nb{a.suffix}.csv"
        shutil.copy(src, dst)
        print(dst.name, "|", msg)
        if not a.dry_run:
            subprocess.run(["kaggle", "competitions", "submit", "-c", COMPETITION, "-f", str(dst), "-m", msg], check=True)


if __name__ == "__main__":
    main()

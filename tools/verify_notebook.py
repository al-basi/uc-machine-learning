"""Reproduction test for experiments/<EXP>/Short_notebook.ipynb (or any notebook path).

    python tools/verify_notebook.py E0001 [--notebook path] [--reference path/to/submission.csv]

1. Fresh venv in cache/verify_venv from requirements.txt (rebuilt when requirements.txt changes).
2. Copies only the notebook into an empty temp folder, blocks outgoing network for the kernel
   (sitecustomize that refuses non-localhost connections), limits threads to 4.
3. Executes with jupyter nbconvert --execute, records wall time and peak RAM of the process tree.
4. Compares the produced submission.csv with the experiment's artifacts/submission.csv.
Writes verify.json next to the notebook.
"""
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
VENV = ROOT / "cache" / "verify_venv"

BLOCK_NET = '''import socket
_orig_connect = socket.socket.connect
def _guard(self, addr, *a, **k):
    host = addr[0] if isinstance(addr, tuple) else addr
    if isinstance(host, str) and host not in ("127.0.0.1", "localhost", "::1"):
        raise OSError("network disabled for reproduction test: " + str(host))
    return _orig_connect(self, addr, *a, **k)
socket.socket.connect = _guard
'''


def venv_python():
    py = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    req = (ROOT / "requirements.txt").read_bytes()
    tag = VENV / "req.sha1"
    h = hashlib.sha1(req).hexdigest()
    if not py.exists() or not tag.exists() or tag.read_text() != h:
        if VENV.exists():
            shutil.rmtree(VENV)
        subprocess.check_call([sys.executable, "-m", "venv", str(VENV)])
        subprocess.check_call([str(py), "-m", "pip", "install", "-q", "-r", str(ROOT / "requirements.txt")])
        tag.write_text(h)
    return py


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_id")
    ap.add_argument("--notebook")
    ap.add_argument("--reference")
    ap.add_argument("--suffix", default="", help="added to the output names, so several runs of a notebook keep their results")
    a = ap.parse_args()
    exp_dir = sorted((ROOT / "experiments").glob(f"{a.exp_id}_*"))[0]
    nb = Path(a.notebook).resolve() if a.notebook else exp_dir / "Short_notebook.ipynb"
    ref = Path(a.reference) if a.reference else exp_dir / "artifacts" / "submission.csv"
    py = venv_python()

    work = Path(tempfile.mkdtemp(prefix="verify_"))
    shutil.copy(nb, work / nb.name)
    guard = work / "_netguard"
    guard.mkdir()
    (guard / "sitecustomize.py").write_text(BLOCK_NET)
    env = dict(os.environ, PYTHONPATH=str(guard), UC_DATA_DIR=str(ROOT / "data"),
               OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
    cmd = [str(py), "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
           "--ExecutePreprocessor.timeout=-1", "--output", "executed.ipynb", nb.name]
    t0 = time.time()
    proc = subprocess.Popen(cmd, cwd=work, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    peak = 0
    ps = psutil.Process(proc.pid)
    while proc.poll() is None:
        try:
            rss = ps.memory_info().rss + sum(c.memory_info().rss for c in ps.children(recursive=True))
            peak = max(peak, rss)
        except psutil.Error:
            pass
        time.sleep(1)
    out = proc.stdout.read()
    wall = time.time() - t0
    res = {"notebook": str(nb.relative_to(ROOT)), "returncode": proc.returncode, "wall_min": wall / 60,
           "peak_ram_gb": peak / 1e9, "threads": 4, "network": "blocked (non-localhost)",
           "machine": (f"IDUN {platform.node()} Slurm job {os.environ['SLURM_JOB_ID']} "
                       f"({os.environ.get('SLURM_CPUS_PER_TASK')} cpus, {os.environ.get('SLURM_MEM_PER_NODE')} MB)"
                       if os.environ.get("SLURM_JOB_ID") else "local i7-1360P (16 GB RAM), threads capped at 4"), "workdir": str(work)}
    sub_path = work / "submission.csv"
    if proc.returncode == 0 and sub_path.exists():
        # keep the notebook's output first, so a missing reference does not lose a run of many hours
        res["sha256"] = hashlib.sha256(sub_path.read_bytes()).hexdigest()
        (exp_dir / "artifacts").mkdir(exist_ok=True)
        shutil.copy(sub_path, exp_dir / "artifacts" / f"submission_from_notebook{a.suffix}.csv")
        s = pd.read_csv(sub_path)
        if not ref.exists():
            res["passed"] = False
            res["log_tail"] = f"no reference file {ref}"
            (nb.parent / (f"verify{a.suffix}.json" if nb.parent == exp_dir else f"verify_{nb.stem}{a.suffix}.json")).write_text(json.dumps(res, indent=1))
            sys.exit(f"no reference file {ref}; the output is in artifacts/submission_from_notebook{a.suffix}.csv")
        r = pd.read_csv(ref)
        res["same_ids"] = bool((s["Run No"].to_numpy() == r["Run No"].to_numpy()).all())
        res["same_columns"] = list(s.columns) == list(r.columns)
        sv, rv = s.iloc[:, 1:].to_numpy().ravel(), r.iloc[:, 1:].to_numpy().ravel()
        res["spearman"] = float(spearmanr(sv, rv).statistic)
        res["max_abs_diff"] = float(np.abs(sv - rv).max())
        res["mean_abs_diff"] = float(np.abs(sv - rv).mean())
        res["passed"] = bool(res["same_ids"] and res["same_columns"] and res["spearman"] >= 0.999)
    else:
        res["passed"] = False
        res["log_tail"] = out[-3000:]
    (nb.parent / (f"verify{a.suffix}.json" if nb.parent == exp_dir else f"verify_{nb.stem}{a.suffix}.json")).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "log_tail"}, indent=1))
    if not res["passed"]:
        print(res.get("log_tail", ""))
    sys.exit(0 if res["passed"] else 1)


if __name__ == "__main__":
    main()

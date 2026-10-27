"""Set git_commit in metrics.json for runs made on IDUN before GIT_COMMIT existed (code state = commit pushed at submit time).

    python tools/fix_git_commit.py E0023=fd5ec54 E0028=ca811e9 ...
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for arg in sys.argv[1:]:
    e, c = arg.split("=")
    p = sorted((ROOT / "experiments").glob(f"{e}_*"))[0] / "metrics.json"
    d = json.loads(p.read_text())
    if str(d.get("git_commit", "")).startswith("nogit"):
        d["git_commit"] = c
        p.write_text(json.dumps(d, indent=1))
        print(e, "->", c)

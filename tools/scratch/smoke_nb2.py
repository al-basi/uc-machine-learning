"""Run the code of Short_notebook_2 with tiny settings (1 epoch, 20 trees, 1 seed) to catch errors before the full run."""
import sys
from pathlib import Path
import nbformat
ROOT = Path(__file__).resolve().parents[2]
nb = nbformat.read(ROOT / "Short_notebook_2.ipynb", as_version=4)
code = "\n\n".join(c.source for c in nb.cells if c.cell_type == "code")
for old, new in [('"epochs": 30', '"epochs": 1'), ("SEEDS = [0, 1, 2]", "SEEDS = [0]"), ("NN_SEEDS = [0, 1]", "NN_SEEDS = [0]"),
                 ('"num_boost_round": 900', '"num_boost_round": 20'), ('OUT_FILE = Path("submission.csv")',
                  'OUT_FILE = Path("tools/scratch/smoke_submission.csv")')]:
    assert old in code, old
    code = code.replace(old, new)
exec(compile(code, "Short_notebook_2", "exec"), {"__name__": "__main__"})

#!/bin/bash
# Run inside a job after all folds of an experiment are done: merge them, then the full fit on all years with test predictions.
#   sbatch ... tools/idun/job.sbatch bash tools/idun/finish.sh E0213 28
set -euo pipefail
python tools/run_exp.py "$1" --merge
python tools/run_exp.py "$1" --after-cv --threads "$2"

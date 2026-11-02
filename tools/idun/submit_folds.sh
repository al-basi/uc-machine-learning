#!/bin/bash
# Submit one Slurm job per fold (2019, 2020, 2021 and the 2022 holdout) for each experiment, run on IDUN after `sync.sh push`.
#   bash tools/idun/submit_folds.sh E0180 E0181 ...
# Afterwards: sync.sh pull <EXP> and python tools/run_exp.py <EXP> --merge (locally).
set -euo pipefail
CPUS=${CPUS:-28}
for e in "$@"; do
  for y in 2019 2020 2021 2022; do
    ssh -o BatchMode=yes idun "cd /cluster/work/alpery/uc-ml/repo && sbatch --parsable --cpus-per-task=$CPUS --mem=64G \
      --time=01:30:00 -J $e-$y tools/idun/job.sbatch python tools/run_exp.py $e --fold $y --threads $CPUS"
  done
done

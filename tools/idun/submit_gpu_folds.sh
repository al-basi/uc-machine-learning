#!/bin/bash
# One GPU job per fold (2019, 2020, 2021, 2022 holdout) for each experiment, after `sync.sh push`.
#   bash tools/idun/submit_gpu_folds.sh exp E0197 ...   (tree models, tools/run_exp.py)
#   bash tools/idun/submit_gpu_folds.sh nn  E0201 ...   (neural nets, tools/run_nn.py --device cuda)
# Afterwards: sync.sh pull <EXP> and python tools/run_exp.py <EXP> --merge (locally).
set -euo pipefail
kind=$1; shift
for e in "$@"; do
  for y in 2019 2020 2021 2022; do
    if [ "$kind" = nn ]; then cmd="python tools/run_nn.py $e --fold $y --device cuda"
    else cmd="python tools/run_exp.py $e --fold $y"; fi
    ssh -o BatchMode=yes idun "cd /cluster/work/alpery/uc-ml/repo && sbatch --parsable --cpus-per-task=16 --mem=128G \
      --time=06:00:00 -J $e-$y tools/idun/gpu.sbatch $cmd"
  done
done

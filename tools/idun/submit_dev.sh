#!/bin/bash
# Submit the dev folds only (2019, 2020, 2021) of each experiment; the 2022 holdout is run after a dev pass.
#   DEP=<jobid> CPUS=28 bash tools/idun/submit_dev.sh E0213 E0214 ...
set -euo pipefail
CPUS=${CPUS:-28}
DEP=${DEP:+--dependency=afterok:$DEP}
for e in "$@"; do
  for y in ${YEARS:-2019 2020 2021}; do
    ssh -o BatchMode=yes idun "cd /cluster/work/alpery/uc-ml/repo && sbatch --parsable $DEP --cpus-per-task=$CPUS --mem=${MEM:-64G} \
      --time=${TIME:-01:30:00} -J $e-$y tools/idun/job.sbatch python tools/run_exp.py $e --fold $y --threads $CPUS"
  done
done

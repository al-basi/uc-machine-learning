#!/bin/bash
# Generic Slurm job: runs the given command inside the repo copy on IDUN with the project venv.
#   sbatch [--cpus-per-task=N --mem=XG --time=HH:MM:SS -J name] tools/idun/job.sbatch <command ...>
#SBATCH --account=share-ie-idi
#SBATCH --partition=CPUQ
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/cluster/work/alpery/uc-ml/logs/%x-%j.out
set -euo pipefail
W=/cluster/work/alpery/uc-ml
module purge
module load Python/3.14.2-GCCcore-15.2.0
source $W/venv/bin/activate
cd $W/repo
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
echo "host $(hostname) cpus ${SLURM_CPUS_PER_TASK:-?} mem ${SLURM_MEM_PER_NODE:-?}MB start $(date)"
"$@"
echo "end $(date)"

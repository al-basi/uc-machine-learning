#!/bin/bash
# Generic GPU Slurm job (one A100: the installed cuDNN 9.24 needs compute capability >= 7.5):
#   sbatch [--cpus-per-task=N --mem=XG --time=HH:MM:SS -J name] tools/idun/job.sbatch <command ...>
#SBATCH --account=share-ie-idi
#SBATCH --partition=GPUQ
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=03:00:00
#SBATCH --output=/cluster/work/alpery/uc-ml/logs/%x-%j.out
set -euo pipefail
W=/cluster/work/alpery/uc-ml
module purge
module load Python/3.14.2-GCCcore-15.2.0
source $W/venv/bin/activate
cd $W/repo
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "host $(hostname) cpus ${SLURM_CPUS_PER_TASK:-?} mem ${SLURM_MEM_PER_NODE:-?}MB start $(date)"
"$@"
echo "end $(date)"

#!/bin/bash
#SBATCH --account=share-ie-idi
#SBATCH --partition=CPUQ
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:40:00
#SBATCH -J uc-venv
#SBATCH --output=/cluster/work/alpery/uc-ml/logs/%x-%j.out
set -euo pipefail
W=/cluster/work/alpery/uc-ml
module purge
module load Python/3.14.2-GCCcore-15.2.0
python -m venv $W/venv
source $W/venv/bin/activate
pip install -q --upgrade pip
pip install -q -r $W/repo/requirements.txt
python -c "import lightgbm, xgboost, pandas, numpy, pyarrow, nbconvert; print('ok', lightgbm.__version__, pandas.__version__)"

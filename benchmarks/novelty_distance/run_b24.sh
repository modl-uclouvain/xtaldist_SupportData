#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --output=logs/b24_%x_%j.out
#SBATCH --error=logs/b24_%x_%j.err
# N24 timing. cpu: sbatch -p shared -c 32 --mem=60G -t 00:30:00 run_b24.sh cpu
#             gpu: sbatch -p gpu --gpus=1 -c 8 --mem=60G -t 00:30:00 run_b24.sh gpu   (each a few minutes)
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance
source /path/to/xtaldist_workspace/novelty_env/bin/activate
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u b24_timing.py "$1"

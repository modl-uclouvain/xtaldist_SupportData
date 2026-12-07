#!/bin/bash
#SBATCH --job-name=e5_task1_k50
#SBATCH --partition=shared
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=logs_e5/%x_%j.out
#SBATCH --error=logs_e5/%x_%j.err
# Same 70,000 structures and settings as job 14937684 (submit_task1.sh), but
# combinatorial seeds from the 50 lattice lengths stored in R (k_seed=50)
# instead of 400. Resumable via --resume (per-batch CSV append).
set -euo pipefail
N=${N_PER_SYSTEM:-10000}
cd /path/to/xtaldist_workspace/xtaldist_development
# Code runs from the repository; run data stay in xtaldist_experiments ($XTALDIST_EXPERIMENTS).
XE="${XTALDIST_EXPERIMENTS:-$PWD/xtaldist_experiments}"
OUT=${OUT_DIR:-$XE/E5_completeness/task1_schiemann_recovery/results_kseed50}
source /path/to/xtaldist_workspace/xtaldist_env/bin/activate
export PYTHONPATH="xtaldist-dev/src:xtaldist-dev/benchmarks:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs_e5
python xtaldist-dev/benchmarks/completeness/task1_schiemann_recovery/run_task1.py \
    --n-per-system $N --k 50 --k-seed 50 --n-random 40 \
    --n-jobs $SLURM_CPUS_PER_TASK --resume --checkpoint-dir $OUT

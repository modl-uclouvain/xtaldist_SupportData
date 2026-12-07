#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --job-name=e11_baselines
#SBATCH --partition=shared
#SBATCH --array=0-6
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --time=01:00:00
#SBATCH --output=logs_e_linearity/e11_baselines_%A_%a.out
#SBATCH --error=logs_e_linearity/e11_baselines_%A_%a.err

set -euo pipefail

ROOT=/path/to/xtaldist_workspace/xtaldist_development
# Code runs from the repository; raw results stay in xtaldist_experiments ($XTALDIST_EXPERIMENTS).
LIN="${XTALDIST_EXPERIMENTS:-$ROOT/xtaldist_experiments}/E_linearity"
SCRIPT_DIR="$ROOT/xtaldist-dev/benchmarks/linearity"
cd "$SCRIPT_DIR"

# --- Conda ---
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ML39

export PYTHONPATH="$SCRIPT_DIR:$ROOT/xtaldist-dev/src:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}

BASELINES=(
    "soap"
    "soap_mu1nu1"
    "soap_mu2"
    "soap_mu2_z"
    "soap_crossover"
    "coulomb_matrix"
    "coulomb_matrix_sorted"
)

ARRAY_IDX=${SLURM_ARRAY_TASK_ID:-0}
REP="${BASELINES[$ARRAY_IDX]}"

echo "=========================================="
echo "E11 chemistry baseline: $REP"
echo "Started: $(date)  Job ID: ${SLURM_JOB_ID:-local}"
echo "CPUs: ${SLURM_CPUS_PER_TASK:-1}"
echo "=========================================="

python task_e11ext_chemistry/run_e11ext_chemistry.py \
    --paths-csv results/e11ext_chemistry_paths.csv \
    --checkpoint-dir "$LIN/task_e11ext_chemistry/results" \
    --k 40 \
    --n-jobs ${SLURM_CPUS_PER_TASK:-1} \
    --per-rep-timeout 120 \
    --resume \
    --representation "$REP"

echo "=========================================="
echo "E11 $REP complete: $(date)"
echo "=========================================="

#!/bin/bash
#SBATCH --job-name=lin_baselines
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --array=0-26
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_experiments/E_linearity/logs_e_linearity/lin_baselines_%A_%a.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_experiments/E_linearity/logs_e_linearity/lin_baselines_%A_%a.err

# Linearity experiments — new gold-standard baselines:
#
# Baselines (index / name):
#   0: geometric_amd          (pure crystal AMD, Widdowson et al.)
#   1: soap                   (full SOAP, no compression — chemistry on)
#   2: soap_geo               (full SOAP — geometry only, dummy species)
#   3: soap_mu1nu1            (Darby mu1nu1 compression)
#   4: soap_mu2               (element-agnostic mu2, 252 dims)
#   5: soap_mu2_z             (mu2 + Z species weighting; soap_mu2_pettifor before the 2026-11-07 rename)
#   6: soap_crossover         (crossover, within-species only)
#   7: coulomb_matrix         (eigenspectrum, 20 dims)
#   8: coulomb_matrix_sorted  (sorted L2 matrix, 400 dims)
#
# NOTE: random null baseline already has results for all 3 tasks
#       (e9/e10/e11_results_random.csv), so it is NOT included here.
#
# Tasks (sub-index):
#   0: E9  strain
#   1: E10 displacement
#   2: E11 chemistry
#
# Array index = baseline_idx * 3 + task_idx  (0–26)
#
# Usage:
#   sbatch submit_baselines_linearity.sh

set -euo pipefail

ROOT=/path/to/xtaldist_workspace/xtaldist_development
# Code runs from the repository; raw results stay in xtaldist_experiments ($XTALDIST_EXPERIMENTS).
LIN="${XTALDIST_EXPERIMENTS:-$ROOT/xtaldist_experiments}/E_linearity"
cd "$ROOT/xtaldist-dev/benchmarks/linearity"
export PYTHONPATH="$(pwd):${ROOT}/xtaldist-dev/src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

mkdir -p "$LIN/logs_e_linearity" "$LIN/task_e9_strain/results" "$LIN/task_e10_displacement/results" "$LIN/task_e11ext_chemistry/results"

# ── Baseline list ──────────────────────────────────────────────────────────
BASELINES=(
    "geometric_amd"
    "soap"
    "soap_geo"
    "soap_mu1nu1"
    "soap_mu2"
    "soap_mu2_z"
    "soap_crossover"
    "coulomb_matrix"
    "coulomb_matrix_sorted"
)

ARRAY_IDX=${SLURM_ARRAY_TASK_ID:-0}
BASELINE_IDX=$(( ARRAY_IDX / 3 ))
TASK_IDX=$(( ARRAY_IDX % 3 ))
REP="${BASELINES[$BASELINE_IDX]}"

echo "=========================================="
echo "Linearity baseline: $REP"
echo "Task: $TASK_IDX (0=E9, 1=E10, 2=E11)  Array idx: $ARRAY_IDX"
echo "Started: $(date)  Job ID: ${SLURM_JOB_ID:-local}"
echo "CPUs: ${SLURM_CPUS_PER_TASK:-1}"
echo "=========================================="

COMMON_ARGS="--k 40 --n-jobs ${SLURM_CPUS_PER_TASK:-1} --per-rep-timeout 120 --resume --representation $REP"

case $TASK_IDX in
    0)
        echo "E9 strain — $REP"
        python task_e9_strain/run_e9_strain.py \
            --paths-csv results/e9_strain_paths.csv \
            --checkpoint-dir "$LIN/task_e9_strain/results" \
            $COMMON_ARGS
        ;;
    1)
        echo "E10 displacement — $REP"
        python task_e10_displacement/run_e10_displacement.py \
            --paths-csv results/e10_displacement_paths.csv \
            --checkpoint-dir "$LIN/task_e10_displacement/results" \
            $COMMON_ARGS
        ;;
    2)
        echo "E11 chemistry — $REP"
        python task_e11ext_chemistry/run_e11ext_chemistry.py \
            --paths-csv results/e11ext_chemistry_paths.csv \
            --checkpoint-dir "$LIN/task_e11ext_chemistry/results" \
            $COMMON_ARGS
        ;;
    *)
        echo "ERROR: Unknown TASK_IDX=$TASK_IDX"
        exit 1
        ;;
esac

echo "=========================================="
echo "Baseline $REP / task $TASK_IDX complete: $(date)"
echo "=========================================="

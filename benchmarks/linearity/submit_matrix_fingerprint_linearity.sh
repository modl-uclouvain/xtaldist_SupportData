#!/bin/bash
#SBATCH --job-name=lin_mf
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=4:00:00
#SBATCH --array=0-2
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_experiments/E_linearity/logs_e_linearity/lin_mf_%A_%a.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_experiments/E_linearity/logs_e_linearity/lin_mf_%A_%a.err

# Linearity experiments with the matrix fingerprint representation:
#   - Embedding: MatterVial PCA-15 (same as JARVIS-optimal and other linearity runs)
#   - w_chem: 0.5 (both geo and chem blocks active for per-block delta)
#   - k: 40 (same as all other linearity runs)
#
# Array tasks:
#   0: E9  strain (all 3 modes: hydrostatic, uniaxial, shear)
#   1: E10 displacement
#   2: E11 chemistry (single-element)
#
# Output files: {task}_results_matrix_fingerprint_pca15.csv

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

AMD_ARGS="--embedding MATTERVIAL_PCA --pca-dim 15"
SUFFIX="_pca15"

TASK_ID=${SLURM_ARRAY_TASK_ID:-0}

echo "=========================================="
echo "Linearity matrix fingerprint (w_chem=0.5)"
echo "Task: $TASK_ID / 3"
echo "Started: $(date)  Job ID: ${SLURM_JOB_ID:-local}"
echo "CPUs: ${SLURM_CPUS_PER_TASK:-1}"
echo "=========================================="

case $TASK_ID in
    0)
        echo "E9 strain, matrix fingerprint, PCA-15"
        python task_e9_strain/run_e9_strain.py \
            --paths-csv results/e9_strain_paths.csv \
            --checkpoint-dir "$LIN/task_e9_strain/results" \
            --k 40 --n-jobs "${SLURM_CPUS_PER_TASK:-1}" \
            --per-rep-timeout 120 --resume \
            --representation matrix_fingerprint \
            $AMD_ARGS \
            --output-suffix ${SUFFIX}
        ;;
    1)
        echo "E10 displacement, matrix fingerprint, PCA-15"
        python task_e10_displacement/run_e10_displacement.py \
            --paths-csv results/e10_displacement_paths.csv \
            --checkpoint-dir "$LIN/task_e10_displacement/results" \
            --k 40 --n-jobs "${SLURM_CPUS_PER_TASK:-1}" \
            --per-rep-timeout 120 --resume \
            --representation matrix_fingerprint \
            $AMD_ARGS \
            --output-suffix ${SUFFIX}
        ;;
    2)
        echo "E11 chemistry, matrix fingerprint, PCA-15"
        python task_e11ext_chemistry/run_e11ext_chemistry.py \
            --paths-csv results/e11ext_chemistry_paths.csv \
            --checkpoint-dir "$LIN/task_e11ext_chemistry/results" \
            --k 40 --n-jobs "${SLURM_CPUS_PER_TASK:-1}" \
            --per-rep-timeout 120 --resume \
            --representation matrix_fingerprint \
            $AMD_ARGS \
            --output-suffix ${SUFFIX}
        ;;
    *)
        echo "ERROR: Unknown TASK_ID=$TASK_ID"
        exit 1
        ;;
esac

echo "=========================================="
echo "Task $TASK_ID complete: $(date)"
echo "=========================================="

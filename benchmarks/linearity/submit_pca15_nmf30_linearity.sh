#!/bin/bash
#SBATCH --job-name=lin_pca15_nmf30
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=4:00:00
#SBATCH --array=0-8
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_experiments/E_linearity/logs_e_linearity/lin_pca15_nmf30_%A_%a.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_experiments/E_linearity/logs_e_linearity/lin_pca15_nmf30_%A_%a.err

# Linearity experiments with the paper-default configuration:
#   - AMD_chem: MatterVial PCA-15 (paper default for chemical AMD blocks)
#   - Composition: MatterVial NMF-30 (paper default for R_ext composition vector)
#
# Array tasks:
#   0: E9  strain, spatial
#   1: E9  strain, chemsort (unrestricted)
#   2: E9  strain, fixed-cell
#   3: E10 displacement, spatial
#   4: E10 displacement, chemsort (unrestricted)
#   5: E10 displacement, fixed-cell
#   6: E11 chemistry, spatial
#   7: E11 chemistry, chemsort
#   8: E11 chemistry, fixed-cell
#
# Output suffixes use _pca15_nmf30 to distinguish from prior runs.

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
COMP_ARGS="--embedding-composition MATTERVIAL_NMF --nmf-dim 30"
SUFFIX="_pca15_nmf30"

TASK_ID=${SLURM_ARRAY_TASK_ID:-0}

echo "=========================================="
echo "Linearity PCA-15 + NMF-30 sweep"
echo "Task: $TASK_ID / 9"
echo "Started: $(date)  Job ID: ${SLURM_JOB_ID:-local}"
echo "CPUs: ${SLURM_CPUS_PER_TASK:-1}"
echo "=========================================="

case $TASK_ID in
    0)
        echo "E9 strain, spatial, PCA-15+NMF-30"
        python task_e9_strain/run_e9_strain.py \
            --paths-csv results/e9_strain_paths.csv \
            --checkpoint-dir "$LIN/task_e9_strain/results" \
            --k 40 --n-jobs "${SLURM_CPUS_PER_TASK:-1}" \
            --per-rep-timeout 120 --resume \
            $AMD_ARGS $COMP_ARGS \
            --output-suffix ${SUFFIX}
        ;;
    1)
        echo "E9 strain, chemsort, PCA-15+NMF-30"
        python task_e9_strain/run_e9_strain.py \
            --paths-csv results/e9_strain_paths.csv \
            --checkpoint-dir "$LIN/task_e9_strain/results" \
            --k 40 --n-jobs "${SLURM_CPUS_PER_TASK:-1}" \
            --per-rep-timeout 120 --resume \
            $AMD_ARGS $COMP_ARGS \
            --chem-sort-mode unrestricted \
            --output-suffix ${SUFFIX}_chemsort
        ;;
    2)
        echo "E9 strain, fixed-cell, PCA-15+NMF-30"
        python task_e9_strain/run_e9_strain.py \
            --paths-csv results/e9_strain_paths.csv \
            --checkpoint-dir "$LIN/task_e9_strain/results" \
            --k 40 --n-jobs "${SLURM_CPUS_PER_TASK:-1}" \
            --per-rep-timeout 120 --resume \
            $AMD_ARGS $COMP_ARGS \
            --chem-sort-mode fixed_cell \
            --output-suffix ${SUFFIX}_chemsort_fixedcell
        ;;
    3)
        echo "E10 displacement, spatial, PCA-15+NMF-30"
        python task_e10_displacement/run_e10_displacement.py \
            --paths-csv results/e10_displacement_paths.csv \
            --checkpoint-dir "$LIN/task_e10_displacement/results" \
            --k 40 --n-jobs "${SLURM_CPUS_PER_TASK:-1}" \
            --per-rep-timeout 120 --resume \
            $AMD_ARGS $COMP_ARGS \
            --output-suffix ${SUFFIX}
        ;;
    4)
        echo "E10 displacement, chemsort, PCA-15+NMF-30"
        python task_e10_displacement/run_e10_displacement.py \
            --paths-csv results/e10_displacement_paths.csv \
            --checkpoint-dir "$LIN/task_e10_displacement/results" \
            --k 40 --n-jobs "${SLURM_CPUS_PER_TASK:-1}" \
            --per-rep-timeout 120 --resume \
            $AMD_ARGS $COMP_ARGS \
            --chem-sort-mode unrestricted \
            --output-suffix ${SUFFIX}_chemsort
        ;;
    5)
        echo "E10 displacement, fixed-cell, PCA-15+NMF-30"
        python task_e10_displacement/run_e10_displacement.py \
            --paths-csv results/e10_displacement_paths.csv \
            --checkpoint-dir "$LIN/task_e10_displacement/results" \
            --k 40 --n-jobs "${SLURM_CPUS_PER_TASK:-1}" \
            --per-rep-timeout 120 --resume \
            $AMD_ARGS $COMP_ARGS \
            --chem-sort-mode fixed_cell \
            --output-suffix ${SUFFIX}_chemsort_fixedcell
        ;;
    6)
        echo "E11 chemistry, spatial, PCA-15+NMF-30"
        python task_e11ext_chemistry/run_e11ext_chemistry.py \
            --paths-csv results/e11ext_chemistry_paths.csv \
            --checkpoint-dir "$LIN/task_e11ext_chemistry/results" \
            --k 40 --n-jobs "${SLURM_CPUS_PER_TASK:-1}" \
            --per-rep-timeout 120 --resume \
            $AMD_ARGS $COMP_ARGS \
            --output-suffix ${SUFFIX}
        ;;
    7)
        echo "E11 chemistry, chemsort, PCA-15+NMF-30"
        python task_e11ext_chemistry/run_e11ext_chemistry.py \
            --paths-csv results/e11ext_chemistry_paths.csv \
            --checkpoint-dir "$LIN/task_e11ext_chemistry/results" \
            --k 40 --n-jobs "${SLURM_CPUS_PER_TASK:-1}" \
            --per-rep-timeout 120 --resume \
            $AMD_ARGS $COMP_ARGS \
            --chem-sort \
            --output-suffix ${SUFFIX}_chemsort
        ;;
    8)
        echo "E11 chemistry, fixed-cell, PCA-15+NMF-30"
        python task_e11ext_chemistry/run_e11ext_chemistry.py \
            --paths-csv results/e11ext_chemistry_paths.csv \
            --checkpoint-dir "$LIN/task_e11ext_chemistry/results" \
            --k 40 --n-jobs "${SLURM_CPUS_PER_TASK:-1}" \
            --per-rep-timeout 120 --resume \
            $AMD_ARGS $COMP_ARGS \
            --chem-sort-fixed-cell \
            --output-suffix ${SUFFIX}_csfc
        ;;
    *)
        echo "ERROR: Unknown TASK_ID=$TASK_ID"
        exit 1
        ;;
esac

echo "=========================================="
echo "Task $TASK_ID complete: $(date)"
echo "=========================================="

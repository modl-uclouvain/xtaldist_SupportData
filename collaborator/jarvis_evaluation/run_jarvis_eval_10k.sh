#!/bin/bash
#SBATCH --job-name=jarvis_e6_10k
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_experiments/jarvis_evaluation/logs/jarvis_e6_10k_%j.out

# ── E6 Locked-10K Sweep Pipeline ──────────────────────────────────────────
# Step 1 (once): build_subsample.py -- stratified 10K sample + KS lock.
# Step 2: run_e6_sweep_10k.py -- full AAMD grid + Tier(b) baselines on the
#         locked subsample, using the geometry/chemistry caching layer so
#         late_fusion/matrix_fingerprint don't redo the neighbour search
#         per w_chem/norm/char_length combo.
#
# Usage (interactive):
#   bash run_jarvis_eval_10k.sh --step subsample
#   bash run_jarvis_eval_10k.sh --step sweep --fusion-modes late_fusion matrix_fingerprint
#
# Usage (SLURM):
#   sbatch run_jarvis_eval_10k.sh --step sweep

set -e

# Code and small results live in the repository. The JARVIS CSVs, GNN embeddings
# and logs stay in the xtaldist_experiments run directory ($XTALDIST_EXPERIMENTS);
# $XTALDIST_JARVIS_DATA overrides the folder holding the two JARVIS CSVs.
REPO_DIR="/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev"
BASE_DIR="${XTALDIST_EXPERIMENTS:-$REPO_DIR/../xtaldist_experiments}"
SCRIPT_DIR="$REPO_DIR/collaborator/jarvis_evaluation"
JARVIS_DATA="${XTALDIST_JARVIS_DATA:-$BASE_DIR/jarvis_evaluation/data}"

JARVIS_STRUCTURES="$JARVIS_DATA/jarvis_dft_3d_with_structures.csv"
JARVIS_FEATURES="$JARVIS_DATA/jarvis_dft_3d_mattervial_features.csv"
STATIC_EMBEDDINGS="$REPO_DIR/benchmarks/elemental_embeddings_benchmarking/elemental_embeddings"

# Repository layout: results/ holds what results/subsample_10k/ held in xtaldist_experiments.
SUBSAMPLE_DIR="$SCRIPT_DIR/results"
LOGS_DIR="$BASE_DIR/jarvis_evaluation/logs"

STEP="sweep"
FUSION_MODES="late_fusion matrix_fingerprint early_fusion cross_term soap xrd mattervial_features"
GNN_EMBEDDINGS_PATH=""
MIN_PER_BIN=""
FULL_INCLUSION_THRESHOLD=""
OUTPUT_SUBDIR=""
N_BOOT=""
ALPHA_MULTIPLIERS=""
NORMS=""
W_CHEM_VALUES=""
CHAR_LENGTHS=""
BOOT_SAMPLE_FRAC=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --step) STEP="$2"; shift 2 ;;
        --fusion-modes) shift; FUSION_MODES=""; while [[ $# -gt 0 && "$1" != --* ]]; do FUSION_MODES="$FUSION_MODES $1"; shift; done ;;
        --gnn-embeddings-path) GNN_EMBEDDINGS_PATH="$2"; shift 2 ;;
        --min-per-bin) MIN_PER_BIN="$2"; shift 2 ;;
        --full-inclusion-threshold) FULL_INCLUSION_THRESHOLD="$2"; shift 2 ;;
        --output-subdir) OUTPUT_SUBDIR="$2"; shift 2 ;;
        --n-boot) N_BOOT="$2"; shift 2 ;;
        --alpha-multipliers) shift; ALPHA_MULTIPLIERS=""; while [[ $# -gt 0 && "$1" != --* ]]; do ALPHA_MULTIPLIERS="$ALPHA_MULTIPLIERS $1"; shift; done ;;
        --norms) shift; NORMS=""; while [[ $# -gt 0 && "$1" != --* ]]; do NORMS="$NORMS $1"; shift; done ;;
        --w-chem-values) shift; W_CHEM_VALUES=""; while [[ $# -gt 0 && "$1" != --* ]]; do W_CHEM_VALUES="$W_CHEM_VALUES $1"; shift; done ;;
        --char-lengths) shift; CHAR_LENGTHS=""; while [[ $# -gt 0 && "$1" != --* ]]; do CHAR_LENGTHS="$CHAR_LENGTHS $1"; shift; done ;;
        --boot-sample-frac) BOOT_SAMPLE_FRAC="$2"; shift 2 ;;
        *) echo "Unknown parameter passed: $1"; exit 1 ;;
    esac
done

mkdir -p "$SUBSAMPLE_DIR" "$LOGS_DIR"

if command -v conda &>/dev/null; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    if conda env list | grep -q "^ML39\s"; then
        conda activate ML39
        echo "Activated ML39 conda environment"
    else
        echo "ERROR: ML39 conda environment not found!"
        exit 1
    fi
fi

export PYTHONPATH="$SCRIPT_DIR:$REPO_DIR/benchmarks/jarvis:$REPO_DIR/src:${PYTHONPATH:-}"
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

cd "$SCRIPT_DIR"

if [[ "$STEP" == "subsample" ]]; then
    echo ">>> Phase A: building locked 10K stratified subsample..."
    time python build_subsample.py \
        --jarvis-structures "$JARVIS_STRUCTURES" \
        --jarvis-features "$JARVIS_FEATURES" \
        --output-dir "$SUBSAMPLE_DIR" \
        ${MIN_PER_BIN:+--min-per-bin "$MIN_PER_BIN"} \
        ${FULL_INCLUSION_THRESHOLD:+--full-inclusion-threshold "$FULL_INCLUSION_THRESHOLD"}

elif [[ "$STEP" == "plot-distributions" ]]; then
    echo ">>> Plotting full-vs-subsample distributions per property..."
    time python plot_subsample_distributions.py \
        --jarvis-structures "$JARVIS_STRUCTURES" \
        --jarvis-features "$JARVIS_FEATURES" \
        --subsample-dir "$SUBSAMPLE_DIR"

elif [[ "$STEP" == "sweep" ]]; then
    SWEEP_OUTPUT_DIR="$SUBSAMPLE_DIR"
    if [[ -n "$OUTPUT_SUBDIR" ]]; then
        SWEEP_OUTPUT_DIR="$SUBSAMPLE_DIR/$OUTPUT_SUBDIR"
    fi
    mkdir -p "$SWEEP_OUTPUT_DIR"
    echo ">>> Phase E: running locked-10K sweep (fusion modes: $FUSION_MODES)..."
    echo ">>> Output dir: $SWEEP_OUTPUT_DIR"
    time python run_e6_sweep_10k.py \
        --jarvis-structures "$JARVIS_STRUCTURES" \
        --jarvis-features "$JARVIS_FEATURES" \
        --static-embeddings-dir "$STATIC_EMBEDDINGS" \
        --subsample-dir "$SUBSAMPLE_DIR" \
        --output-dir "$SWEEP_OUTPUT_DIR" \
        --fusion-modes $FUSION_MODES \
        ${GNN_EMBEDDINGS_PATH:+--gnn-embeddings-path "$GNN_EMBEDDINGS_PATH"} \
        ${N_BOOT:+--n-boot "$N_BOOT"} \
        ${ALPHA_MULTIPLIERS:+--alpha-multipliers $ALPHA_MULTIPLIERS} \
        ${NORMS:+--norms $NORMS} \
        ${W_CHEM_VALUES:+--w-chem-values $W_CHEM_VALUES} \
        ${CHAR_LENGTHS:+--char-lengths $CHAR_LENGTHS} \
        ${BOOT_SAMPLE_FRAC:+--boot-sample-frac "$BOOT_SAMPLE_FRAC"}
elif [[ "$STEP" == "wilcoxon" ]]; then
    echo ">>> Post-processing: Wilcoxon signed-rank tests on best AAMD vs baselines..."
    time python run_e6_wilcoxon.py \
        --jarvis-structures "$JARVIS_STRUCTURES" \
        --jarvis-features "$JARVIS_FEATURES" \
        --static-embeddings-dir "$STATIC_EMBEDDINGS" \
        --subsample-dir "$SUBSAMPLE_DIR" \
        --output-dir "$SUBSAMPLE_DIR" \
        ${GNN_EMBEDDINGS_PATH:+--gnn-embeddings-path "$GNN_EMBEDDINGS_PATH"}
else
    echo "Unknown --step: $STEP (expected 'subsample', 'plot-distributions', 'sweep', or 'wilcoxon')"
    exit 1
fi

echo ""
echo "========================================================"
echo "  E6 10K pipeline step '$STEP' complete."
echo "  Check outputs in: $SUBSAMPLE_DIR"
echo "========================================================"

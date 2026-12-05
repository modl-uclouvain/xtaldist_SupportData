#!/bin/bash
#SBATCH --job-name=precompute_gnn
#SBATCH --partition=debug-gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --gres=gpu:1
#SBATCH --time=2:00:00
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_experiments/jarvis_evaluation/logs/precompute_gnn_%j.out

# ── Precompute GNN Embeddings for JARVIS Evaluation ───────────────────────
# Runs live MatterVial inference on JARVIS structures and saves node matrices
# to HDF5 for reuse in evaluation runs.
#
# Usage:
#   sbatch run_precompute_gnn.sh --conda-env ML39 --models ml39
#   sbatch run_precompute_gnn.sh --conda-env orb_env --models orb

set -e

# ── Configuration ─────────────────────────────────────────────────────────
BASE_DIR="/path/to/xtaldist_workspace/xtaldist_development/xtaldist_experiments"
SCRIPT_DIR="$BASE_DIR/jarvis_evaluation"
PIPELINE_DIR="$BASE_DIR/elemental_embeddings_pipeline"

# Data inputs
JARVIS_STRUCTURES="$SCRIPT_DIR/data/jarvis_dft_3d_with_structures.csv"
JARVIS_FEATURES="$SCRIPT_DIR/data/jarvis_dft_3d_mattervial_features.csv"
STATIC_EMBEDDINGS="$PIPELINE_DIR/elemental_embeddings"

# Outputs
OUTPUT_DIR="$SCRIPT_DIR/gnn_embeddings"
LOGS_DIR="$SCRIPT_DIR/logs"

# Default Arguments
CONDA_ENV="ML39"
MODELS="ml39"
BATCH_SIZE=2000

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --conda-env=*)  CONDA_ENV="${1#*=}"; shift ;;
        --conda-env)    CONDA_ENV="$2"; shift 2 ;;
        --models=*)     MODELS="${1#*=}"; shift ;;
        --models)       MODELS="$2"; shift 2 ;;
        --batch-size=*) BATCH_SIZE="${1#*=}"; shift ;;
        --batch-size)   BATCH_SIZE="$2"; shift 2 ;;
        --batch_size=*) BATCH_SIZE="${1#*=}"; shift ;;
        --batch_size)   BATCH_SIZE="$2"; shift 2 ;;
        *) echo "Unknown parameter passed: $1"; exit 1 ;;
    esac
done

# Auto-set models based on conda env if not explicitly set
if [[ "$MODELS" == "ml39" && "$CONDA_ENV" == "orb_env" ]]; then
    MODELS="orb"
elif [[ "$MODELS" == "orb" && "$CONDA_ENV" == "ML39" ]]; then
    MODELS="ml39"
fi

# ── Setup directories ─────────────────────────────────────────────────────
mkdir -p "$OUTPUT_DIR" "$LOGS_DIR"

echo "========================================================"
echo "  Precompute GNN Embeddings"
echo "========================================================"
echo "  Structures:       $JARVIS_STRUCTURES"
echo "  Features:         $JARVIS_FEATURES"
echo "  Static Embeddings:$STATIC_EMBEDDINGS"
echo "  Output:           $OUTPUT_DIR"
echo "  Conda Env:        $CONDA_ENV"
echo "  Models:           $MODELS"
echo "  Batch Size:       $BATCH_SIZE"
echo "========================================================"
echo ""

# ── Environment setup ─────────────────────────────────────────────────────
if command -v conda &>/dev/null; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    # Activate the specified conda environment
    if conda env list | grep -q "^${CONDA_ENV}\s"; then
        conda activate "$CONDA_ENV"
        echo "Activated $CONDA_ENV conda environment"
    else
        echo "ERROR: $CONDA_ENV conda environment not found!"
        exit 1
    fi
fi

# Ensure python modules can find your utility scripts
export PYTHONPATH="$SCRIPT_DIR:$PIPELINE_DIR:$PYTHONPATH"
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

cd "$SCRIPT_DIR"

# ── Run Precomputation ────────────────────────────────────────────────────
echo ">>> Launching precompute_gnn_embeddings.py..."
time python precompute_gnn_embeddings.py \
    --jarvis-structures "$JARVIS_STRUCTURES" \
    --jarvis-features "$JARVIS_FEATURES" \
    --output-dir "$OUTPUT_DIR" \
    --models "$MODELS" \
    --batch-size "$BATCH_SIZE" \
    --static-embeddings-dir "$STATIC_EMBEDDINGS"

echo ""
echo "========================================================"
echo "  GNN embeddings precomputation complete."
echo "  Check outputs in: $OUTPUT_DIR"
echo "========================================================"

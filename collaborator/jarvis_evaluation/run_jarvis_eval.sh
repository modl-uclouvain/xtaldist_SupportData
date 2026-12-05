#!/bin/bash
#SBATCH --job-name=jarvis_eval
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=150G
#SBATCH --time=20:00:00
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_experiments/jarvis_evaluation/logs/jarvis_eval_%j.out

# ── JARVIS Embeddings Evaluation Pipeline ─────────────────────────────────
# Evaluates local consistency, regression error, and spatial autocorrelation
# of different embedding distance metrics on the JARVIS DFT 3D dataset.
#
# Usage (interactive test):
#   bash run_jarvis_eval.sh --test --n-test 100 --fusion-mode matrix_fingerprint
#
# Usage (SLURM full run):
#   sbatch run_jarvis_eval.sh --fusion-mode matrix_fingerprint

set -e

# ── Configuration ─────────────────────────────────────────────────────────
# Base directories (adapt these if your jarvis CSVs are stored elsewhere)
BASE_DIR="/path/to/xtaldist_workspace/xtaldist_development/xtaldist_experiments"
SCRIPT_DIR="$BASE_DIR/jarvis_evaluation"
PIPELINE_DIR="$BASE_DIR/elemental_embeddings_pipeline"

# Data inputs
JARVIS_STRUCTURES="$SCRIPT_DIR/data/jarvis_dft_3d_with_structures.csv"
JARVIS_FEATURES="$SCRIPT_DIR/data/jarvis_dft_3d_mattervial_features.csv"
STATIC_EMBEDDINGS="$PIPELINE_DIR/elemental_embeddings"

# Outputs
OUTPUT_DIR="$SCRIPT_DIR/results"
LOGS_DIR="$SCRIPT_DIR/logs"
GNN_EMBEDDINGS_DIR="$SCRIPT_DIR/gnn_embeddings"

# Default Arguments
FUSION_MODE="matrix_fingerprint"
TEST_FLAG=""
N_TEST="1000"
K_NN="10"
GNN_EMBEDDINGS_PATH=""

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --fusion-mode=*) FUSION_MODE="${1#*=}"; shift ;;
        --fusion-mode)   FUSION_MODE="$2"; shift 2 ;;
        --test)          TEST_FLAG="--test"; shift ;;
        --n-test=*)      N_TEST="${1#*=}"; shift ;;
        --n-test)        N_TEST="$2"; shift 2 ;;
        --k-nn=*)        K_NN="${1#*=}"; shift ;;
        --k-nn)          K_NN="$2"; shift 2 ;;
        --gnn-embeddings-path=*) GNN_EMBEDDINGS_PATH="${1#*=}"; shift ;;
        --gnn-embeddings-path)   GNN_EMBEDDINGS_PATH="$2"; shift 2 ;;
        *) echo "Unknown parameter passed: $1"; exit 1 ;;
    esac
done

# ── Setup directories ─────────────────────────────────────────────────────
mkdir -p "$OUTPUT_DIR" "$LOGS_DIR"

# Auto-detect GNN embeddings if not specified
if [[ -z "$GNN_EMBEDDINGS_PATH" ]]; then
    if [[ -f "$GNN_EMBEDDINGS_DIR/gnn_embeddings_full.h5" ]]; then
        GNN_EMBEDDINGS_PATH="$GNN_EMBEDDINGS_DIR/gnn_embeddings_full.h5"
        echo "Auto-detected full 832-dim GNN embeddings (ML39 + ORB)"
    elif [[ -f "$GNN_EMBEDDINGS_DIR/gnn_embeddings_ml39.h5" ]]; then
        GNN_EMBEDDINGS_PATH="$GNN_EMBEDDINGS_DIR/gnn_embeddings_ml39.h5"
        echo "Auto-detected ML39 GNN embeddings (576-dim)"
    elif [[ -f "$GNN_EMBEDDINGS_DIR/gnn_embeddings_orb.h5" ]]; then
        GNN_EMBEDDINGS_PATH="$GNN_EMBEDDINGS_DIR/gnn_embeddings_orb.h5"
        echo "Auto-detected ORB GNN embeddings (256-dim)"
    fi
fi

echo "========================================================"
echo "  JARVIS Distance Metric Evaluation"
echo "========================================================"
echo "  Structures:       $JARVIS_STRUCTURES"
echo "  Features:         $JARVIS_FEATURES"
echo "  Static Embeddings:$STATIC_EMBEDDINGS"
echo "  Output:           $OUTPUT_DIR"
echo "  Fusion Mode:      $FUSION_MODE"
echo "  GNN Embeddings:   ${GNN_EMBEDDINGS_PATH:-"Live inference (not precomputed)"}"
echo "  Test Mode:        ${TEST_FLAG:-"OFF (Running full dataset)"}"
if [[ -n "$TEST_FLAG" ]]; then
echo "  N Test Samples:   $N_TEST"
fi
echo "========================================================"
echo ""

# ── Environment setup ─────────────────────────────────────────────────────
if command -v conda &>/dev/null; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    # We strictly require ML39 for the dynamic GNN embeddings
    if conda env list | grep -q "^ML39\s"; then
        conda activate ML39
        echo "Activated ML39 conda environment"
    else
        echo "ERROR: ML39 conda environment not found! Required for live GNN inference."
        exit 1
    fi
fi

# Ensure python modules can find your utility scripts
export PYTHONPATH="$SCRIPT_DIR:$PIPELINE_DIR:$PYTHONPATH"
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

cd "$SCRIPT_DIR"

# ── Run Evaluation ────────────────────────────────────────────────────────
echo ">>> Launching jarvis_evaluation.py..."
time python jarvis_evaluation.py \
    --jarvis-structures "$JARVIS_STRUCTURES" \
    --jarvis-features "$JARVIS_FEATURES" \
    --static-embeddings-dir "$STATIC_EMBEDDINGS" \
    --output-dir "$OUTPUT_DIR" \
    --fusion-mode "$FUSION_MODE" \
    ${GNN_EMBEDDINGS_PATH:+--gnn-embeddings-path "$GNN_EMBEDDINGS_PATH"} \
    # --k-nn "$K_NN" \
    $TEST_FLAG ${TEST_FLAG:+--n-test $N_TEST}

echo ""
echo "========================================================"
echo "  Evaluation pipeline complete."
echo "  Check outputs in: $OUTPUT_DIR"
echo "========================================================"
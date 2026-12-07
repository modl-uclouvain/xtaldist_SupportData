#!/bin/bash
#SBATCH --job-name=xtaldist_pipeline
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=6:00:00
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/elemental_embeddings_benchmarking/logs_pipeline/pipeline_%j.out

# ── Alexandria Elemental Embedding Pipeline ────────────────────────────────
# Run all phases sequentially to generate elemental embeddings and validation
# figures for the xtaldist paper.
#
# Usage (interactive):
#   bash run_all_phases.sh [--phases 1,2,3] [--skip-tests]
#
# Usage (SLURM):
#   sbatch run_all_phases.sh
#
# Each phase can also be run independently:
#   python phase1_global_embeddings.py
#   python phase2_hull_embeddings.py
#   python phase3_property_analysis.py
#   python phase4_std_analysis.py
#   python phase5_dynamic_embeddings.py   # requires ml39 environment

set -e

# ── Configuration ─────────────────────────────────────────────────────────
# Absolute paths — required because SLURM copies the script to /var/spool/slurmd/
SCRIPT_DIR="/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/elemental_embeddings_benchmarking"
BASE_DIR="/path/to/xtaldist_workspace/alexandria_full_db/alexandria_mv1_featurized"
OUTPUT_DIR="$SCRIPT_DIR/elemental_embeddings"
FIGURES_DIR="$SCRIPT_DIR/figures"
LOGS_DIR="$SCRIPT_DIR/logs_pipeline"
PARQUET_DIR="$BASE_DIR/alexandria_parquet"
ATOMIC_DIR="$BASE_DIR/alexandria_atomic_features"

# Parse arguments
PHASES="1,2,3,4"     # Comma-separated: 1,2,3,4,5,6,7,8,9
SKIP_TESTS=""
SKIP_AGGREGATION=""
SKIP_RQ3=""
SKIP_RQ6=""
HULL_THRESHOLD="0.05"
N_STRUCTURES="2000"
N_PAIRS="1000"
FORCE_REFIT=""
N_COMPONENTS="700"

# Phase 5 specific
N_RANDOM_PAIRS="1000"
N_ISO_PAIRS="1000"
ISO_BATCH_SIZE="10000"
MAX_ATOMS="10"
N_SUBSTITUTIONS="1000"
RADIUS_TOLERANCE="0.20"
RUN_ONLY=""

# Phase 9 specific
COHERENCE_DIR="$BASE_DIR/xtaldist_experiments/E5_completeness/task3_composition_injectivity/results"
SKIP_RQ3_9=""
SKIP_AMD_9=""
SKIP_PROP_9=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --phases=*) PHASES="${1#*=}"; shift ;;
        --phases)   PHASES="$2"; shift 2 ;;
        --skip-tests) SKIP_TESTS="--skip-tests"; shift ;;
        --skip-aggregation) SKIP_AGGREGATION="--skip-aggregation"; shift ;;
        --skip-rq3) SKIP_RQ3="--skip-rq3"; shift ;;
        --skip-rq6) SKIP_RQ6="--skip-rq"; shift ;;
        --hull-threshold=*) HULL_THRESHOLD="${1#*=}"; shift ;;
        --hull-threshold)   HULL_THRESHOLD="$2"; shift 2 ;;
        --n-structures=*)   N_STRUCTURES="${1#*=}"; shift ;;
        --n-structures)     N_STRUCTURES="$2"; shift 2 ;;
        --n-pairs=*)        N_PAIRS="${1#*=}"; shift ;;
        --n-pairs)          N_PAIRS="$2"; shift 2 ;;
        --n-recon=*)        N_PAIRS="${1#*=}"; shift ;;
        --n-recon)          N_PAIRS="$2"; shift 2 ;;
        --force-refit)      FORCE_REFIT="--force-refit"; shift ;;
        --n-components=*)   N_COMPONENTS="${1#*=}"; shift ;;
        --n-components)     N_COMPONENTS="$2"; shift 2 ;;
        --n-random-pairs=*) N_RANDOM_PAIRS="${1#*=}"; shift ;;
        --n-random-pairs)   N_RANDOM_PAIRS="$2"; shift 2 ;;
        --n-iso-pairs=*)    N_ISO_PAIRS="${1#*=}"; shift ;;
        --n-iso-pairs)      N_ISO_PAIRS="$2"; shift 2 ;;
        --iso-batch-size=*) ISO_BATCH_SIZE="${1#*=}"; shift ;;
        --iso-batch-size)   ISO_BATCH_SIZE="$2"; shift 2 ;;
        --max-atoms=*)      MAX_ATOMS="${1#*=}"; shift ;;
        --max-atoms)        MAX_ATOMS="$2"; shift 2 ;;
        --n-substitutions=*) N_SUBSTITUTIONS="${1#*=}"; shift ;;
        --n-substitutions)  N_SUBSTITUTIONS="$2"; shift 2 ;;
        --radius-tolerance=*) RADIUS_TOLERANCE="${1#*=}"; shift ;;
        --radius-tolerance) RADIUS_TOLERANCE="$2"; shift 2 ;;
        --run-only=*) RUN_ONLY="${1#*=}"; shift ;;
        --run-only)   RUN_ONLY="$2"; shift 2 ;;
        --skip-rq3-9)   SKIP_RQ3_9="--skip-rq3"; shift ;;
        --skip-amd-9)   SKIP_AMD_9="1"; shift ;;
        --skip-prop-9)  SKIP_PROP_9="1"; shift ;;
        --coherence-dir=*) COHERENCE_DIR="${1#*=}"; shift ;;
        --coherence-dir)   COHERENCE_DIR="$2"; shift 2 ;;
        *) shift ;;
    esac
done

# ── Environment setup ─────────────────────────────────────────────────────
if command -v conda &>/dev/null; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    if conda env list | grep -q "^ML39\s"; then
        conda activate ML39
        echo "Activated ML39 conda environment"
    elif conda env list | grep -q "^orb_env\s"; then
        conda activate orb_env
        echo "Activated orb_env conda environment (ML39 not found)"
    else
        echo "WARNING: Neither ML39 nor orb_env found, using base environment"
    fi
fi

# Ensure pipeline directory on PYTHONPATH
export PYTHONPATH="$SCRIPT_DIR:$PYTHONPATH"
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH

# Install h5py if needed
python -c "import h5py" 2>/dev/null || pip install h5py --quiet

# ── Setup directories ─────────────────────────────────────────────────────
mkdir -p "$OUTPUT_DIR" "$FIGURES_DIR" "$LOGS_DIR"

echo "========================================================"
echo "  Alexandria Elemental Embedding Pipeline"
echo "========================================================"
echo "  Base dir:     $BASE_DIR"
echo "  Output:       $OUTPUT_DIR"
echo "  Figures:      $FIGURES_DIR"
echo "  Phases:       $PHASES"
echo "  Hull threshold: ${HULL_THRESHOLD} eV/atom"
echo "========================================================"
echo ""

cd "$SCRIPT_DIR"

# ── Phase 1: Global Embeddings ────────────────────────────────────────────
if [[ ",$PHASES," == *",1,"* ]]; then
    echo ">>> Phase 1: Global Elemental Embeddings"
    if [[ -z "$SKIP_AGGREGATION" ]]; then
        echo "    Aggregating all 51 atomic feature files..."
    else
        echo "    Skipping aggregation, loading existing embeddings..."
    fi
    time python phase1_global_embeddings.py \
        --data-dir "$ATOMIC_DIR" \
        --output-dir "$OUTPUT_DIR" \
        --figures-dir "$FIGURES_DIR" \
        $SKIP_AGGREGATION \
        $SKIP_TESTS
    echo ">>> Phase 1 complete."
    echo ""

    echo ">>> Phase 1 (RQ): Representational Quality Assessment"
    time python phase1_representational_quality.py \
        --output-dir "$OUTPUT_DIR" \
        --figures-dir "$FIGURES_DIR" \
        $SKIP_RQ3
    echo ">>> Phase 1 RQ complete."
    echo ""
fi

# ── Phase 2: Hull Embeddings ──────────────────────────────────────────────
if [[ ",$PHASES," == *",2,"* ]]; then
    echo ">>> Phase 2: Convex Hull Embeddings (threshold=${HULL_THRESHOLD} eV/atom)"
    time python phase2_hull_embeddings.py \
        --parquet-dir "$PARQUET_DIR" \
        --data-dir "$ATOMIC_DIR" \
        --output-dir "$OUTPUT_DIR" \
        --figures-dir "$FIGURES_DIR" \
        --hull-threshold "$HULL_THRESHOLD" \
        --n-structures "$N_STRUCTURES" \
        $SKIP_AGGREGATION \
        $SKIP_TESTS
    echo ">>> Phase 2 complete."
    echo ""

    echo ">>> Phase 2-RQ: Representational Quality (Global vs Hull)"
    time python phase2_representational_quality.py \
        --output-dir "$OUTPUT_DIR" \
        --figures-dir "$FIGURES_DIR" \
        $SKIP_RQ3
    echo ">>> Phase 2-RQ complete."
    echo ""
fi

# ── Phase 3: Property Analysis ────────────────────────────────────────────
if [[ ",$PHASES," == *",3,"* ]]; then
    echo ">>> Phase 3: Property Clustering (band gap, stability)"
    time python phase3_property_analysis.py \
        --parquet-dir "$PARQUET_DIR" \
        --output-dir "$OUTPUT_DIR" \
        --figures-dir "$FIGURES_DIR" \
        --n-structures "$N_STRUCTURES" \
        $SKIP_TESTS
    echo ">>> Phase 3 complete."
    echo ""

    echo ">>> Phase 3-xtaldist: Geometry-Aware AMD Assessment"
    time python phase3_xtaldist_assessment.py \
        --parquet-dir "$PARQUET_DIR" \
        --output-dir "$OUTPUT_DIR" \
        --figures-dir "$FIGURES_DIR" \
        --n-per-class 75 \
        --k-amd 50
    echo ">>> Phase 3-xtaldist complete."
    echo ""
fi

# ── Phase 4: Std / Disorder Analysis ─────────────────────────────────────
if [[ ",$PHASES," == *",4,"* ]]; then
    echo ">>> Phase 4: Standard Deviation & Disorder Analysis"
    time python phase4_std_analysis.py \
        --output-dir "$OUTPUT_DIR" \
        --parquet-dir "$PARQUET_DIR" \
        --figures-dir "$FIGURES_DIR" \
        $SKIP_TESTS
    echo ""
    echo ">>> Phase 4 (hull variant):"
    time python phase4_std_analysis.py \
        --output-dir "$OUTPUT_DIR" \
        --parquet-dir "$PARQUET_DIR" \
        --figures-dir "$FIGURES_DIR" \
        --use-hull \
        $SKIP_TESTS
    echo ""
    echo ">>> Phase 4 HEA phase formation test:"
    time python phase4_hea_test.py \
        --output-dir "$OUTPUT_DIR" \
        --figures-dir "$FIGURES_DIR" \
        --hea-db "$SCRIPT_DIR/data/HEA_database.csv"
    echo ">>> Phase 4 complete."
    echo ""
fi

# ── Phase 5: Dynamic Embeddings (optional, ml39 only) ────────────────────
if [[ ",$PHASES," == *",5,"* ]]; then
    echo ">>> Phase 5: Dynamic Embeddings (requires ml39 environment)"
    if conda env list 2>/dev/null | grep -q "^ML39\s"; then
        conda activate ML39
        time python phase5_dynamic_embeddings.py \
            --parquet-dir "$PARQUET_DIR" \
            --atomic-dir "$ATOMIC_DIR" \
            --output-dir "$OUTPUT_DIR" \
            --figures-dir "$FIGURES_DIR" \
            --n-structures 20 \
            --n-recon "$N_PAIRS" \
            --n-random-pairs "$N_RANDOM_PAIRS" \
            --n-iso-pairs "$N_ISO_PAIRS" \
            --iso-batch-size "$ISO_BATCH_SIZE" \
            --max-atoms "$MAX_ATOMS" \
            --n-substitutions "$N_SUBSTITUTIONS" \
            --radius-tolerance "$RADIUS_TOLERANCE" \
            ${RUN_ONLY:+--run-only "$RUN_ONLY"} \
            $SKIP_TESTS
        echo ">>> Phase 5 complete."
    else
        echo "    WARNING: ML39 conda environment not found. Skipping Phase 5."
        echo "    Activate ml39 and run: python phase5_dynamic_embeddings.py"
    fi
    echo ""
fi

# ── Phase 6: PCA Dimensionality Shootout (optional, ml39 only) ──────────────
if [[ ",$PHASES," == *",6,"* ]]; then
    echo ">>> Phase 6: PCA Dimensionality Shootout (requires ml39 environment)"
    if conda env list 2>/dev/null | grep -q "^ML39\s"; then
        conda activate ML39
        time python phase6_pca_shootout.py \
            --parquet-dir "$PARQUET_DIR" \
            --atomic-dir "$ATOMIC_DIR" \
            --output-dir "$OUTPUT_DIR" \
            --figures-dir "$FIGURES_DIR" \
            --n-pairs "$N_PAIRS" \
            --k-amd 50 \
            $SKIP_RQ6
        echo ">>> Phase 6 complete."
    else
        echo "    WARNING: ML39 conda environment not found. Skipping Phase 6."
        echo "    Activate ml39 and run: python phase6_pca_shootout.py"
    fi
    echo ""
fi

# ── Phase 7: Dynamic PCA Shootout (optional, ml39 only) ─────────────────────
if [[ ",$PHASES," == *",7,"* ]]; then
    echo ">>> Phase 7: Dynamic Embedding PCA Shootout (requires ml39 environment)"
    if conda env list 2>/dev/null | grep -q "^ML39\s"; then
        conda activate ML39
        time python phase7_dynamic_pca_shootout.py \
            --atomic-dir    "$ATOMIC_DIR" \
            --parquet-dir   "$PARQUET_DIR" \
            --output-dir    "$OUTPUT_DIR" \
            --figures-dir   "$FIGURES_DIR" \
            --n-pairs       "$N_PAIRS" \
            --k-amd         50 \
            --n-components  "$N_COMPONENTS" \
            $FORCE_REFIT
        echo ">>> Phase 7 complete."
    else
        echo "    WARNING: ML39 conda environment not found. Skipping Phase 7."
        echo "    Activate ml39 and run: python phase7_dynamic_pca_shootout.py"
    fi
    echo ""
fi

# ── Phase 8: Final Validation — k=10 fixed-point + w_chem sweep ─────────────
if [[ ",$PHASES," == *",8,"* ]]; then
    echo ">>> Phase 8: Final Validation (k=10 dual compression + w_chem sweep)"
    if conda env list 2>/dev/null | grep -q "^ML39\s"; then
        conda activate ML39
        time python phase8_final_validation.py \
            --atomic-dir  "$ATOMIC_DIR" \
            --parquet-dir "$PARQUET_DIR" \
            --output-dir  "$OUTPUT_DIR" \
            --figures-dir "$FIGURES_DIR" \
            --n-pairs     "$N_PAIRS" \
            --k-amd       50
        echo ">>> Phase 8 complete."
    else
        echo "    WARNING: ML39 conda environment not found. Skipping Phase 8."
        echo "    Activate ml39 and run: python phase8_final_validation.py"
    fi
    echo ""
fi

# ── Phase 9: Compression-Method RQ + AMD + Property Sweep ───────────────────
if [[ ",$PHASES," == *",9,"* ]]; then
    echo ">>> Phase 9: Compression-Method RQ + AMD + Property Sweep"
    if conda env list 2>/dev/null | grep -q "^ML39\s"; then
        conda activate ML39

        # Phase 9 scripts live in the benchmarks directory, not the pipeline dir
        BENCH_DIR="$BASE_DIR/xtaldist-dev/benchmarks/elemental_embeddings_benchmarking"
        cd "$BENCH_DIR"

        # 9a: RQ sweep (RQ1–RQ4)
        if [[ -z "$SKIP_RQ3_9" ]]; then
            echo "    9a: RQ1–RQ4 sweep (includes UMAP trustworthiness) ..."
        else
            echo "    9a: RQ1/RQ2/RQ4 sweep (RQ3 skipped) ..."
        fi
        time python phase9_compression_rq_sweep.py \
            --figures-dir   "$FIGURES_DIR" \
            --output-dir    "$OUTPUT_DIR" \
            --coherence-dir "$COHERENCE_DIR" \
            $SKIP_RQ3_9
        echo "    9a complete."

        # 9b: AMD correlation
        if [[ -z "$SKIP_AMD_9" ]]; then
            echo "    9b: AMD-vs-Chamfer correlation sweep ..."
            time python phase9_compression_amd_correlation.py \
                --parquet-dir   "$PARQUET_DIR" \
                --atomic-dir    "$ATOMIC_DIR" \
                --output-dir    "$OUTPUT_DIR" \
                --figures-dir   "$FIGURES_DIR" \
                --coherence-dir "$COHERENCE_DIR" \
                --n-pairs       "$N_PAIRS" \
                --k-amd         50
            echo "    9b complete."
        else
            echo "    9b: Skipped (--skip-amd-9)."
        fi

        # 9c: Property correlation
        if [[ -z "$SKIP_PROP_9" ]]; then
            echo "    9c: Property correlation (band gap + metal/insulator) ..."
            time python phase9_compression_property_correlation.py \
                --parquet-dir   "$PARQUET_DIR" \
                --figures-dir   "$FIGURES_DIR" \
                --coherence-dir "$COHERENCE_DIR" \
                --n-structures   "$N_STRUCTURES"
            echo "    9c complete."
        else
            echo "    9c: Skipped (--skip-prop-9)."
        fi

        echo ">>> Phase 9 complete."
    else
        echo "    WARNING: ML39 conda environment not found. Skipping Phase 9."
        echo "    Activate ML39 and run:"
        echo "      python phase9_compression_rq_sweep.py"
        echo "      python phase9_compression_amd_correlation.py"
        echo "      python phase9_compression_property_correlation.py"
    fi
    echo ""
fi

# ── Summary ────────────────────────────────────────────────────────────────
echo "========================================================"
echo "  Pipeline complete."
echo "  Embeddings: $OUTPUT_DIR"
echo "  Figures:    $FIGURES_DIR"
echo "========================================================"
echo ""
echo "Output files:"
ls -lh "$OUTPUT_DIR"/*.h5 "$OUTPUT_DIR"/*.json 2>/dev/null || true
echo ""
echo "Figures generated:"
ls "$FIGURES_DIR"/*.png 2>/dev/null | wc -l

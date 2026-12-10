# Sourced by the run_es_*.sh job scripts (element spaces, DESIGN_element_spaces.md section 7).
REPO=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev
ES=$REPO/benchmarks/element_spaces
RESULTS=$ES/results
export ALEX_MP20_DIR=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/data/alex_mp_20
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
NJ=${SLURM_CPUS_PER_TASK:-4}
mkdir -p "$RESULTS" "$ES/logs"

_check_imports() {
    python - "$REPO" "$@" <<'EOF'
import importlib, sys
repo, mods = sys.argv[1], sys.argv[2:]
for m in mods:
    importlib.import_module(m)
import xtaldist
from xtaldist.embeddings import Embedding, load_embeddings
assert xtaldist.__file__.startswith(repo + "/src/"), f"xtaldist imported from {xtaldist.__file__}"
assert len(load_embeddings(Embedding.GM_ELEMENT_SPACE, route="net", dim=8)) == 86
print("imports ok:", " ".join(mods), "| xtaldist from", xtaldist.__file__)
EOF
}

use_novelty() {  # b15g (as the registered b15 runs)
    deactivate 2>/dev/null || true
    source /path/to/xtaldist_workspace/novelty_env/bin/activate
    export PYTHONPATH=$REPO/src
    _check_imports numpy scipy sklearn h5py joblib pandas pymatgen pyarrow
}

use_xtaldist() {  # e8, e4, task 3c, RQ, pytest (as the registered e8/e4 runs)
    deactivate 2>/dev/null || true
    source /path/to/xtaldist_workspace/xtaldist_env/bin/activate
    export PYTHONPATH=$REPO/src
    _check_imports numpy scipy sklearn h5py joblib pandas pymatgen pyarrow umap pytest
}

# Run a command unless its output file exists (outputs are written once at the end, so an existing
# file is a finished run; it is never overwritten).
run_unless_exists() {
    local out=$1; shift
    if [[ -e "$out" ]]; then
        echo "skip (exists): $out"
    else
        echo "=== $(date +%T) $* -> $out"
        "$@"
        [[ -e "$out" ]] || { echo "expected output missing: $out" >&2; return 1; }
    fi
}

#!/bin/bash
#SBATCH --job-name=rcan_debug
#SBATCH --partition=debug
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/test_rcan_debug_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/test_rcan_debug_%j.err

set -euo pipefail
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

source /path/to/xtaldist_workspace/xtaldist_env/bin/activate
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/scripts

TESTOUT=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/cache/debug_rcan_test.h5
rm -f "$TESTOUT"

echo "=== Run 1: 500 structs, chunk=200 (should do 2 full + 1 partial chunk) ==="
python build_r_canonical_cache.py --split val --n-jobs 4 --limit 500 --chunk-size 200 --out "$TESTOUT"

echo "=== Inspect after run 1 ==="
python -c "
import h5py, numpy as np
with h5py.File('$TESTOUT', 'r') as f:
    print('done_chunks:', f['done_chunks'][:])
    print('r_vector shape:', f['r_vector'].shape)
    print('n_total:', f.attrs.get('n_total'))
    print('r_vector[0,:5]:', f['r_vector'][0,:5])
    print('count[:5]:', f['count'][:5])
    print('sg[:5]:', f['sg'][:5])
"

echo "=== Run 2: resume (should skip all 3 done chunks) ==="
python build_r_canonical_cache.py --split val --n-jobs 4 --limit 500 --chunk-size 200 --out "$TESTOUT"

echo "=== Cleanup ==="
rm -f "$TESTOUT"
echo "PASS"

#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=debug
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=30
#SBATCH --mem=60G
#SBATCH --job-name=rext_collapse

cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance

/path/to/xtaldist_workspace/xtaldist_env/bin/python -c "
import pickle, numpy as np, sys
sys.path.insert(0, '.')
sys.path.insert(0, '../src')
from pathlib import Path
from xtaldist import structure_to_rext
from joblib import Parallel, delayed

CACHE = Path('data/rext_cache')
N7_DIR = Path('data/n7_cache_lc')
DIM = 157

def _one(s):
    try:
        return structure_to_rext(s, with_metadata=False).vector()
    except Exception:
        return None

for lev in ['0.90', '1.00']:
    dst = CACHE / f'collapse_{lev}.npz'
    if dst.exists():
        print(f'cached collapse_{lev}')
        continue
    p = N7_DIR / f'collapse_{lev}_structs.pkl'
    with open(p, 'rb') as fh:
        structs = pickle.load(fh)['structures']
    reps = Parallel(n_jobs=30)(delayed(_one)(s) for s in structs)
    ok = np.array([r is not None for r in reps])
    rows = np.full((len(reps), DIM), np.nan)
    for i, r in enumerate(reps):
        if r is not None:
            rows[i] = r
    np.savez_compressed(dst, rows=rows, ok=ok)
    print(f'collapse_{lev} n={len(reps)} ok={int(ok.sum())}')
"

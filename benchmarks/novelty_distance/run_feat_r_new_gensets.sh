#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=feat_r_new
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=feat_r_new_gensets_%j.log
#SBATCH --error=feat_r_new_gensets_%j.err
# CPU featurization of R features for xtalmet_mattergen and xtalmet_diffcsppp.
# Writes gen_xtalmet_mattergen.npz and gen_xtalmet_diffcsppp.npz to
# data/n1_cache/mp20_k50_w0.5_lc/ so that b1_gensets_tnovd.py picks them up.
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
PY=/path/to/xtaldist_workspace/xtaldist_env/bin/python
cd "$HERE"

OMP_NUM_THREADS=1 "$PY" - << 'PYEOF'
import sys, pickle, numpy as np
from pathlib import Path

HERE = Path(__file__).parent if '__file__' in dir() else Path('.')
sys.path.insert(0, str(HERE))
from ndutils.paths import DATA_DIR, STATIC_EMB_H5
from ndutils.rfeatures import load_static_embeddings, r_feature_matrix, N_GAUSS

GEN_SETS_DIR = DATA_DIR / "gen_sets" / "mp20"
CACHE = DATA_DIR / "n1_cache" / "mp20_k50_w0.5_lc"
CACHE.mkdir(parents=True, exist_ok=True)

emb = load_static_embeddings(STATIC_EMB_H5)

for name in ["xtalmet_mattergen", "xtalmet_diffcsppp"]:
    out_npz = CACHE / f"gen_{name}.npz"
    if out_npz.exists():
        print(f"{out_npz.name} already exists, skipping")
        continue
    pkl = GEN_SETS_DIR / f"{name}.pkl"
    with open(pkl, "rb") as fh:
        obj = pickle.load(fh)
    structs = obj["structures"] if isinstance(obj, dict) else obj
    print(f"Featurizing {name}: {len(structs)} structures ...")
    rows = r_feature_matrix(structs, emb, k=50, w_chem=0.5, scale="lc", n_jobs=16)
    ok = np.isfinite(rows).all(1)
    print(f"  ok: {ok.sum()}/{len(ok)}")
    np.savez_compressed(out_npz, rows=rows, ok=ok)
    print(f"  wrote {out_npz}")
PYEOF

#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=refeat_dcpp
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=01:30:00
#SBATCH --output=logs/refeat_dcpp_%j.out
#SBATCH --error=logs/refeat_dcpp_%j.err
# Re-featurize xtalmet_diffcsppp f_R rows at lc scale (the Nov 9 run
# feat_r_new_gensets_16746340 left 1946/5000 rows NaN; the same
# structures featurize cleanly now) and re-score all gen sets with
# b1_gensets_tnovd.py --scale lc.
#
# LIMIT=<n>  debug mode: featurize the first n structures into the
#            scratch dir only, check ok==n, and stop (no cache/JSON write).
# Resumable: step 1 is skipped when the cache npz already has ok==5000.
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source /path/to/xtaldist_workspace/xtaldist_env/bin/activate
cd "$HERE"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
LIMIT="${LIMIT:-0}"

python - "$LIMIT" << 'PYEOF'
import sys, pickle, shutil, numpy as np
sys.path.insert(0, ".")
from ndutils.paths import DATA_DIR, STATIC_EMB_H5
from ndutils.rfeatures import load_static_embeddings, r_feature_matrix

limit = int(sys.argv[1])
name = "xtalmet_diffcsppp"
cache = DATA_DIR / "n1_cache" / "mp20_k50_w0.5_lc"
out = cache / f"gen_{name}.npz"
if limit == 0 and out.exists() and int(np.load(out)["ok"].sum()) == 5000:
    print(f"{out.name} already complete, skipping featurization")
    sys.exit(0)
with open(DATA_DIR / "gen_sets" / "mp20" / f"{name}.pkl", "rb") as fh:
    structs = pickle.load(fh)["structures"]
if limit:
    structs = structs[:limit]
emb = load_static_embeddings(STATIC_EMB_H5)
rows = r_feature_matrix(structs, emb, k=50, w_chem=0.5, scale="lc", n_jobs=16)
ok = np.isfinite(rows).all(1)
print(f"ok: {ok.sum()}/{len(ok)}  dim={rows.shape[1]}")
if limit:
    dbg = DATA_DIR.parent / "logs" / f"refeat_dcpp_debug_{limit}.npz"
    np.savez_compressed(dbg, rows=rows, ok=ok)
    sys.exit(0 if ok.all() else 1)
if not ok.all():
    sys.exit(f"still {int((~ok).sum())} failed rows; not overwriting cache")
bak = cache / f"gen_{name}.partial_3054ok_20261109.npz"
if out.exists() and not bak.exists():
    shutil.copy2(out, bak)
np.savez_compressed(out, rows=rows, ok=ok)
print(f"wrote {out}")
PYEOF

if [ "$LIMIT" != "0" ]; then
  echo "debug mode (LIMIT=$LIMIT): featurization passed, skipping scoring"
  exit 0
fi

JSON=data/n1_tnovd_r_mp20_lc.json
BAK=data/n1_tnovd_r_mp20_lc.pre_dcpp_refeat_20261112.json
[ -e "$BAK" ] || cp -p "$JSON" "$BAK"
python b1_gensets_tnovd.py --scale lc --n-jobs 16

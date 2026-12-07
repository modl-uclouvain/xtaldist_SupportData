#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=01:00:00
#SBATCH --job-name=b21_feat
#SBATCH --output=logs/b21_feat_%j.out
#SBATCH --error=logs/b21_feat_%j.err
# N21 GPU: GNN (cftd_gnn) + MACE-MP-0b3 (mace_proj128) features of the full MP-20 training split
# (27,136; train.csv order) -> data/features/b2_mp20/train_full.parquet. Measured 3-5 min per 5k
# (b14_feat) -> ~20-30 min, ceiling 1 h.
# TEST=1: featurise the first 64 MP-20 test structures and compare with the stored clean_test.parquet.
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source /path/to/xtaldist_workspace/novelty_env/bin/activate
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
cd "$HERE"
echo "Start: $(date)"; python -c 'import torch; print("cuda", torch.cuda.is_available())'
if [ "${TEST:-0}" = 1 ]; then
  OMP_NUM_THREADS=8 python featurize_learned.py --source pkl:data/gen_sets/mp20/clean_test.pkl --n 64 \
    --out /tmp/b21_feat_test_$SLURM_JOB_ID.parquet --which mace_proj128,cftd_gnn
  python - <<PY
import numpy as np, pandas as pd
a=pd.read_parquet("/tmp/b21_feat_test_$SLURM_JOB_ID.parquet"); b=pd.read_parquet("data/features/b2_mp20/clean_test.parquet").set_index("material_id").loc[a.material_id]
for k in ("cftd_gnn","mace_proj128"):
    print(k, "max abs diff", float(np.abs(np.vstack(a[k])-np.vstack(b[k])).max()))
PY
  OMP_NUM_THREADS=8 python featurize_learned.py --source mp20:train --n 64 --out /tmp/b21_feat_train_$SLURM_JOB_ID.parquet \
    --which mace_proj128,cftd_gnn && echo "mp20:train source OK"
else
  OMP_NUM_THREADS=8 python featurize_learned.py --source mp20:train --out data/features/b2_mp20/train_full.parquet \
    --which mace_proj128,cftd_gnn
fi
echo "End: $(date)"

#!/bin/bash
#SBATCH --job-name=b22_ecu
#SBATCH --partition=gpu
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=01:00:00
#SBATCH --output=logs/b22_ecu_%j.out
#SBATCH --error=logs/b22_ecu_%j.err
# N22: released ecumetric descriptor (featurize_ecumetric.py, official pooling + scaler) for
#   (a) the 7 copy-detection query sets (data/n13_full/sets/<set>.pkl, ids row<i>)
#   (b) the full MP-20 training split (train.csv order)
#   (c) the 1,997 structures of the polymorph pairs (data/t5_3_pair_structures.pkl, ids = material ids)
# Earlier runs: 8,000 structures in < 1 min (16394977) -> ~65k structures ~10 min, ceiling 1 h.
# TEST=1: 32 structures of the Alex-MP-20 val pool, compared with the stored b4_ecumetric.parquet.
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance
PY=/path/to/xtaldist_workspace/ecumetric_env/bin/python
OUT=data/features/n22_ecumetric; mkdir -p $OUT
echo "Start: $(date)"
if [ "${TEST:-0}" = 1 ]; then
  $PY featurize_ecumetric.py --source pkl:data/n4_cache/alex_mp20_val_8000.pkl --n 32 --out /tmp/b22_test_$SLURM_JOB_ID.parquet
  $PY - <<PY
import numpy as np, pandas as pd
a = pd.read_parquet("/tmp/b22_test_$SLURM_JOB_ID.parquet"); b = pd.read_parquet("data/features/b4_ecumetric.parquet").set_index("material_id").loc[a.material_id]
c = [x for x in a.columns if x != "material_id"][0]; print("column", c)
print("max abs diff", float(np.abs(np.vstack(a[c]) - np.vstack(b[c])).max()))
PY
  $PY featurize_ecumetric.py --source pkl:data/t5_3_pair_structures.pkl --n 8 --out /tmp/b22_t53_$SLURM_JOB_ID.parquet && echo "pair source OK"
  $PY featurize_ecumetric.py --source pkl:data/n13_full/sets/gen_adit.pkl --n 8 --out /tmp/b22_adit_$SLURM_JOB_ID.parquet && echo "set source OK"
else
  for s in test gen_mattergen gen_diffcsp gen_diffcsppp gen_cdvae gen_adit gen_chemeleon; do
    [ -f $OUT/$s.parquet ] || $PY featurize_ecumetric.py --source pkl:data/n13_full/sets/$s.pkl --out $OUT/$s.parquet
  done
  [ -f $OUT/train_full.parquet ] || $PY featurize_ecumetric.py --source mp20:train --out $OUT/train_full.parquet
  [ -f $OUT/t5_3_pairs.parquet ] || $PY featurize_ecumetric.py --source pkl:data/t5_3_pair_structures.pkl --out $OUT/t5_3_pairs.parquet
fi
echo "End: $(date)"

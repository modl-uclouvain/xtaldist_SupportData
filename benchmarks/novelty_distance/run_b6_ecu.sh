#!/bin/bash
#SBATCH --job-name=b6_ecu
#SBATCH --partition=shared
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=logs/b6_ecu_%j.out

cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance
PY=/path/to/xtaldist_workspace/xtaldist_env/bin/python
set -e

# merge ecumetric into the db + query learned-features parquets
$PY - <<'EOF'
import pandas as pd
from pathlib import Path
base = Path("data")
db_old = pd.read_parquet(base / "features/b6_db.parquet")
db_new = pd.read_parquet(base / "features/b6_db_ecumetric.parquet")
m = db_old.merge(db_new, on="material_id", how="left")
m.to_parquet(base / "features/b6_db_v2.parquet", index=False)
print("db merged", m.shape, list(m.columns))
qd_old = base / "n6_cache/qfeats"
qd_new = base / "n6_cache/qfeats_ecu"
qd_out = base / "n6_cache/qfeats_v2"
qd_out.mkdir(exist_ok=True)
for p in sorted(qd_old.glob("*.parquet")):
    a = pd.read_parquet(p)
    b = pd.read_parquet(qd_new / p.name)
    mm = a.merge(b, on="material_id", how="left")
    mm.to_parquet(qd_out / p.name, index=False)
    print("q", p.name, mm.shape, list(mm.columns))
EOF

# rescore retrieval (all npz caches hit -> fast) for both scales
for s in lc a0; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 $PY b6_retrieval.py \
    --scale $s --n-db 100000 --n-queries 300 \
    --db-features data/features/b6_db_v2.parquet \
    --query-feats-dir data/n6_cache/qfeats_v2
done
echo "B6_ECU_DONE"

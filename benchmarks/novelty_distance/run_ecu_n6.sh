#!/bin/bash
#SBATCH --job-name=ecu_n6
#SBATCH --partition=gpu
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=4:00:00
#SBATCH --output=logs/ecu_n6_%j.out

cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance
PY=/path/to/xtaldist_workspace/ecumetric_env/bin/python
mkdir -p data/n6_cache/qfeats_ecu

$PY featurize_ecumetric.py \
    --source pkl:data/n6_cache/db_100000.pkl \
    --out data/features/b6_db_ecumetric.parquet --batch 64

for tag in 0.0_0.0 0.005_0.01 0.01_0.02 0.02_0.05; do
  $PY featurize_ecumetric.py \
    --source "pkl:data/n6_cache/queries_${tag}.pkl" \
    --out "data/n6_cache/qfeats_ecu/${tag}.parquet" --batch 64
done
echo "ECU_N6_DONE"

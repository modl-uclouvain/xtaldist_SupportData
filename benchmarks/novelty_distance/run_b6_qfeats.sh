#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=00:45:00
#SBATCH --job-name=b6_qfeats
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance/logs/b6q_%j.out

set -euo pipefail
ND="/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance"
source /path/to/xtaldist_workspace/novelty_env/bin/activate
cd "$ND"
mkdir -p data/n6_cache/qfeats
for tag in 0.0_0.0 0.005_0.01 0.01_0.02 0.02_0.05; do
  python featurize_learned.py \
    --source "pkl:data/n6_cache/queries_${tag}.pkl" \
    --which cftd_gnn,mace_proj128 \
    --out "data/n6_cache/qfeats/${tag}.parquet"
done

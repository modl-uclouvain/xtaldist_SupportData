#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=04:00:00
#SBATCH --job-name=nd_feat_tc
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance/logs/feattc_%j.out
set -euo pipefail
ND="/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance"
cd "$ND"
for S in train calib; do
  OMP_NUM_THREADS=1 /path/to/xtaldist_workspace/novelty_env/bin/python featurize_learned.py \
    --source "pkl:data/gen_sets/mp20/$S.pkl" --out "data/features/b2_mp20/$S.parquet" \
    --which mace_proj128,cftd_gnn
done

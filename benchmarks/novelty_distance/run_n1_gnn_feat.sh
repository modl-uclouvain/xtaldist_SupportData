#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=04:00:00
#SBATCH --job-name=n1_gnn_feat
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance/logs/n1gnn_%j.out

set -euo pipefail
ND="/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance"
OUT="$ND/data/features/n1_gnn"
cd "$ND"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/path/to/xtaldist_workspace/novelty_env/bin/python
$PY featurize_learned.py --source mp20:train --n 20000 --out "$OUT/train_20000.parquet" --which cftd_gnn
$PY featurize_learned.py --source mp20:val --n 5000 --out "$OUT/eval_5000.parquet" --which cftd_gnn

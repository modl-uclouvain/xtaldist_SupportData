#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=04:00:00
#SBATCH --job-name=nd_leak_refeat
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance/logs/leakrefeat_%j_%a.out
#SBATCH --array=0-3

set -euo pipefail
ND="/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance"
GS="$ND/data/gen_sets/mp20"
B2="$ND/data/features/b2_mp20"
cd "$ND"

LEVS=(0.00 0.10 0.20 0.30)
LEV=${LEVS[$SLURM_ARRAY_TASK_ID]}
OUT="$B2/corrupt_train_leak_${LEV}.parquet"
if [ -f "$OUT" ]; then echo "$OUT exists, skipping"; exit 0; fi
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /path/to/xtaldist_workspace/novelty_env/bin/python \
    featurize_learned.py --source "pkl:$GS/corrupt_train_leak_${LEV}.pkl" \
    --out "$OUT" --which mace_proj128,cftd_gnn

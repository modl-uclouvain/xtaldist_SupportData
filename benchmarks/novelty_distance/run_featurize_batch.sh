#!/bin/bash
#SBATCH --partition=visu
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=04:00:00
#SBATCH --job-name=nd_feat_batch
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance/logs/featbatch_%j.out
#SBATCH --array=0-99

set -euo pipefail
ND="/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance"
GS="${GSDIR:-$ND/data/gen_sets/mp20}"
OUT="${OUTDIR:-$ND/data/features/b2_mp20}"
WHICH="${WHICH:-mace_proj128,cftd_gnn}"

cd "$ND"
mapfile -t PKLS < <(ls "$GS"/*.pkl 2>/dev/null | sort)
N=${#PKLS[@]}
echo "gen-set pkls: $N"
if [ "${SLURM_ARRAY_TASK_ID:-0}" -ge "$N" ]; then
  echo "array id ${SLURM_ARRAY_TASK_ID} >= $N, exiting"
  exit 0
fi
P="${PKLS[$SLURM_ARRAY_TASK_ID]}"
STEM=$(basename "$P" .pkl)
if [ -f "$OUT/$STEM.parquet" ]; then
  echo "$STEM.parquet exists, skipping"
  exit 0
fi
mkdir -p "$OUT"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /path/to/xtaldist_workspace/novelty_env/bin/python \
    featurize_learned.py --source "pkl:$P" --out "$OUT/$STEM.parquet" --which "$WHICH"

#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=04:00:00
#SBATCH --job-name=feat_new_gensets
#SBATCH --output=feat_new_gensets_%j.log
#SBATCH --error=feat_new_gensets_%j.err
#SBATCH --array=84-85
# GPU featurization (GNN + MACE) for xtalmet_diffcsppp and xtalmet_mattergen.
# Array indices 84 and 85 (0-indexed) in the sorted gen_sets/mp20/*.pkl list.
set -euo pipefail
ND="/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance"
GS="$ND/data/gen_sets/mp20"
OUT="$ND/data/features/b2_mp20"
WHICH="mace_proj128,cftd_gnn"

cd "$ND"
mapfile -t PKLS < <(ls "$GS"/*.pkl | sort)
P="${PKLS[$SLURM_ARRAY_TASK_ID]}"
STEM=$(basename "$P" .pkl)
if [ -f "$OUT/$STEM.parquet" ]; then
  echo "$STEM.parquet exists, skipping"
  exit 0
fi
mkdir -p "$OUT"
echo "Featurizing $STEM ..."
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /path/to/xtaldist_workspace/novelty_env/bin/python \
  featurize_learned.py --source "pkl:$P" --out "$OUT/$STEM.parquet" --which "$WHICH"

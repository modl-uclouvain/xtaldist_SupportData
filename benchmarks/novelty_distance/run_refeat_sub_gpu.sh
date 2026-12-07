#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=04:00:00
#SBATCH --job-name=nd_sub_refeat
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance/logs/subrefeat_%j_%a.out
#SBATCH --array=0-32

set -euo pipefail
ND="/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance"
GS="$ND/data/gen_sets/mp20"
B2="$ND/data/features/b2_mp20"
N7="$ND/data/features/n7_collapse"
mkdir -p "$B2" "$N7"
cd "$ND"

JOBS=()
for cn in sub_random sub_group; do
  for lev in 0.00 0.10 0.20 0.30 0.40 0.50 0.60 0.70 0.80 0.90 1.00; do
    JOBS+=("pkl:$GS/corrupt_${cn}_${lev}.pkl|$B2/corrupt_${cn}_${lev}.parquet|mace_proj128,cftd_gnn")
  done
done
for lev in 0.00 0.10 0.20 0.30 0.40 0.50 0.60 0.70 0.80 0.90 1.00; do
  JOBS+=("pkl:$ND/data/n7_cache_lc/collapse_${lev}_structs.pkl|$N7/collapse_${lev}.parquet|cftd_gnn")
done

N=${#JOBS[@]}
echo "jobs: $N"
if [ "${SLURM_ARRAY_TASK_ID:-0}" -ge "$N" ]; then
  echo "array id ${SLURM_ARRAY_TASK_ID} >= $N, exiting"; exit 0
fi
IFS='|' read -r SRC OUT WHICH <<< "${JOBS[$SLURM_ARRAY_TASK_ID]}"
if [ -f "$OUT" ]; then echo "$OUT exists, skipping"; exit 0; fi
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /path/to/xtaldist_workspace/novelty_env/bin/python \
    featurize_learned.py --source "$SRC" --out "$OUT" --which "$WHICH"

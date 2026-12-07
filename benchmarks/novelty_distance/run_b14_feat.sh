#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=debug-gpu
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=01:00:00
#SBATCH --job-name=b14_feat
#SBATCH --output=logs/b14_feat_%j.out
#SBATCH --error=logs/b14_feat_%j.err
# N14 component D, GPU: GNN (cftd_gnn) + MACE-MP-0b3 (mace_proj128) features of the n14 sets.
# Builds the relaxed sets first (b14_dsets.py relaxed) and refuses to run unless every relaxation
# chunk (20 per set, 7 sets) exists. Measured: 3-5 min per 5k set on one GPU (job 16746291);
# 12 sets on 4 GPUs ~20 min, ceiling 1 h.
set -euo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source /path/to/xtaldist_workspace/novelty_env/bin/activate
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
cd "$HERE"
echo "Start: $(date)"
n=$(ls data/n13_full/C/ | grep -cE "^(test|gen_[a-z]+)_relax_[0-9]{5}\.pkl$")
[ "$n" -eq 140 ] || { echo "relaxation incomplete: $n/140 chunks"; exit 1; }
[ -f data/gen_sets/mp20/n14_relaxed_test.pkl ] || python -u b14_dsets.py relaxed
GS=data/gen_sets/mp20; OUT=data/features/b2_mp20
todo=(); for p in $GS/n14_*.pkl; do s=$(basename $p .pkl); [ -f $OUT/$s.parquet ] || todo+=($s); done
echo "to featurise: ${todo[*]}"
for g in 0 1 2 3; do
  ( for k in "${!todo[@]}"; do
      [ $((k % 4)) -eq $g ] || continue; s=${todo[$k]}
      CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=8 python featurize_learned.py --source pkl:$GS/$s.pkl \
        --out $OUT/$s.parquet --which mace_proj128,cftd_gnn > logs/b14_feat_${SLURM_JOB_ID}_$s.log 2>&1 \
        && echo "done $s" || echo "FAILED $s"
    done ) &
done
wait
echo "End: $(date)"

#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
# Unconditional MatterGen samples for Table 5 (v6, 2026-12-04, author request): mattergen_base (Alex-MP-20) and the
# control mp_20_base (MP-20), public checkpoints of github.com/microsoft/mattergen (commit in mattergen_git.txt).
# One part = BATCH x NB samples with seed SEED0 + part, written to data/mattergen_samples/<model>/part_<PP>/;
# a part with generated_crystals_cif.zip is skipped (resumable per part).
# Usage: sbatch -p debug-gpu -t 0:30:00 --export=ALL,MODEL=mattergen_base,PARTS=0,BATCH=100,NB=1,TAG=_smoke mattergen_gen.sh
#        sbatch -p gpu -a 0-9 --export=ALL,MODEL=<m>,BATCH=100,NB=5 mattergen_gen.sh   (part = array index)
set -euo pipefail
DEV=/path/to/xtaldist_workspace/xtaldist_development
source /path/to/xtaldist_workspace/mattergen_env/bin/activate
python -c "import torch; assert torch.cuda.is_available(); print('gpu', torch.cuda.get_device_name(0))"
OUT=$DEV/data/mattergen_samples${TAG:-}/$MODEL
mkdir -p $OUT
git -C $DEV/external/mattergen log -1 --format="%H %cd" > $OUT/../mattergen_git.txt
PARTS=${PARTS:-$SLURM_ARRAY_TASK_ID}
SEED0=${SEED0:-1000}
for p in ${PARTS//:/ }; do
  d=$OUT/part_$(printf %02d $p)
  [[ -s $d/generated_crystals_cif.zip ]] && { echo "part $p exists"; continue; }
  t=$(date +%s)
  mattergen-generate $d --pretrained-name=$MODEL --batch_size=$BATCH --num_batches $NB --seed=$((SEED0 + p)) --record_trajectories=False
  echo "part $p: $((BATCH * NB)) samples in $(( $(date +%s) - t )) s"
done
echo "done $(date)"

#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=debug-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=01:30:00
#SBATCH --job-name=kcurr_dbg
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/diagnostics/ranker_kcurr/kcurr_dbg_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/diagnostics/ranker_kcurr/kcurr_dbg_%j.err
# (A) K-schedule check: 200 rows, K doubles each epoch (16..256); 3 epochs, then resume to 5.
# (B) Timing: one K=256 epoch on 20000 rows for k=50 and k=200 (fp32, batch 32, 4 workers).
set -uo pipefail
PY=/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
D=/path/to/xtaldist_workspace/xtaldist_development/diagnostics/ranker_kcurr
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
C50=common/cache; S50=_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5
C200=cache; S200=_full_mattervial_pca_d40_k200_klat200_compmattervial_v20261117_cache.h5
K50="--train_cache $C50/train$S50 --val_cache $C50/val$S50 --test_cache $C50/test$S50 --k 50 --k_lat 50 --comp_dim 30"
K200="--train_cache $C200/train$S200 --val_cache $C200/val$S200 --test_cache $C200/test$S200"
COMMON="--batch_size 32 --workers 4 --no_amp --no_wandb"
rm -rf $D/run_A $D/run_B50 $D/run_B200
export PROBE_LIMIT=200
echo "== A: epochs 1-3"; $PY -u $D/width_probe.py $K50 $COMMON --k_negatives_schedule 1 --epochs 3 --save_dir $D/run_A 2>&1 | tr "\r" "\n" | grep -E "PROBE|^Epoch|Test|Error|Traceback|line [0-9]"
echo "== A: resume to 5"; $PY -u $D/width_probe.py $K50 $COMMON --k_negatives_schedule 1 --epochs 5 --save_dir $D/run_A --resume $D/run_A/last.pt 2>&1 | tr "\r" "\n" | grep -E "PROBE|^Epoch|Test|Resum|Error|Traceback|line [0-9]"
$PY -c "import json;h=json.load(open('$D/run_A/training_history.json'));print('history epochs',[r['epoch'] for r in h])
import torch;c=torch.load('$D/run_A/best_model.pt',weights_only=False);print('best epoch',c['epoch'])"
export PROBE_LIMIT=20000
for k in 50 200; do
  V=K$k; echo "== B: k=$k K=256 20000 rows"; T0=$(date +%s)
  $PY -u $D/width_probe.py ${!V} $COMMON --k_negatives_start 256 --epochs 1 --save_dir $D/run_B$k 2>&1 | tr "\r" "\n" | grep -E "PROBE|^Epoch|Test|Error|Traceback|line [0-9]"
  echo "ELAPSED_S $(( $(date +%s) - T0 ))"
done

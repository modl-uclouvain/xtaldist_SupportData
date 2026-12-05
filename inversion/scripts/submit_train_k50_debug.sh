#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=debug-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=00:30:00
#SBATCH --job-name=k50_dbg
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/logs_retrain/k50_dbg_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/logs_retrain/k50_dbg_%j.err
# k=50 debug: 1 epoch each of ranker and transport (fp32) to check the layout and time an epoch.
# Measured (job 17051627): ranker ~3 min/epoch, transport ~7.5 min/epoch at k=50 fp32.
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
for m in wyckoff transport; do
  T0=$(date +%s)
  EPOCHS=1 DIRTAG=_debug bash scripts/submit_train_k50.sh $m 2>&1 | tr '\r' '\n' | grep -vE "it/s, loss|^\s*$" | tail -12
  echo "ELAPSED_S $m $(( $(date +%s) - T0 ))"
done

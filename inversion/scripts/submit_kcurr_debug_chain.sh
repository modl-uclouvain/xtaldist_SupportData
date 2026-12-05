#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=debug-gpu
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --job-name=kcurr_chain
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/logs_retrain/%x_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/logs_retrain/%x_%j.err
# One 2 h debug-gpu piece of the two K-curriculum ranker retrains (v20261117 k=200 and k50), one per GPU.
# Each run resumes from its last.pt (written atomically every epoch), so pieces chain with
# --dependency=afterany. A finished run (test_metrics.json present) is skipped; when both are finished
# the piece cancels the fallback gpu-partition jobs given in FALLBACK_JOBS.
set -uo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
export DIRTAG=_kcurr
D200=wyckoff/checkpoints_wyckoff_ranker_v20261117_kcurr
D50=wyckoff/checkpoints_wyckoff_ranker_k50_kcurr
pids=()
if [ ! -f $D200/test_metrics.json ]; then
  CUDA_VISIBLE_DEVICES=0 bash scripts/submit_retrain.sh wyckoff > logs_retrain/kcurr_chain_${SLURM_JOB_ID}_v200.log 2>&1 &
  pids+=($!)
fi
if [ ! -f $D50/test_metrics.json ]; then
  CUDA_VISIBLE_DEVICES=1 bash scripts/submit_train_k50.sh wyckoff > logs_retrain/kcurr_chain_${SLURM_JOB_ID}_k50.log 2>&1 &
  pids+=($!)
fi
for p in "${pids[@]}"; do wait $p; done
if [ -f $D200/test_metrics.json ] && [ -f $D50/test_metrics.json ]; then
  echo "$(date) both retrains finished; cancelling fallback jobs ${FALLBACK_JOBS:-none}"
  [ -n "${FALLBACK_JOBS:-}" ] && scancel ${FALLBACK_JOBS}
  scancel --me --name=kcurr_chain --state=PENDING
fi

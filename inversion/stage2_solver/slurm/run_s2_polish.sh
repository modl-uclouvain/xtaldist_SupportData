#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/stage2_solver/logs/%x_%A_%a.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/stage2_solver/logs/%x_%A_%a.err
# Phase S2b (CPU): residuals, Wr / P1g polishes, matching (oracle_polish.py), one chunk per array task, one worker per CPU.
# SET=u252|g304; optional CHUNKS (loop instead of the array id), CONFIGS, ROWS, LIMIT, TAG, POST=1 (T1 post check),
# SUMMARY=1 (oracle summary on the TAG files).
source /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/stage2_solver/slurm/env.sh
: "${SET:?}"
for CH in ${CHUNKS:-${SLURM_ARRAY_TASK_ID:-0}}; do
  $PY -u oracle_polish.py --set $SET --chunk $CH --workers ${SLURM_CPUS_PER_TASK:-1} ${CONFIGS:+--configs $CONFIGS} \
      ${ROWS:+--rows $ROWS} ${LIMIT:+--limit $LIMIT} ${TAG:+--tag $TAG}
done
if [ "${POST:-0}" = 1 ]; then $PY -u tests/t1_port_check.py --post oracle/g304_S-C0${TAG}.jsonl; fi
if [ "${SUMMARY:-0}" = 1 ]; then
  XTALDIST_INV=$INV $PY -u /path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/inversion/scripts/stage2_oracle_summary_20261201.py \
      --tag "$TAG" --out $S2/oracle/oracle_summary${TAG}.json --force
fi
sstat -j ${SLURM_JOB_ID}.batch --format=MaxRSS 2>/dev/null || true

#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/stage2_solver/logs/%x_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/stage2_solver/logs/%x_%j.err
# Our coordinate fit on the solver-comparison rows (oracle_ours.py). SET=u252|g304, CONFIGS="O-A1 ...",
# optional ROWS="r1 r2 ..." and TAG (tests; T4 compares with heldout/oracle/t1_fit_final.jsonl when T4=1).
source /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/stage2_solver/slurm/env.sh
: "${SET:?}" "${CONFIGS:?}"
$PY -u oracle_ours.py --set $SET --configs $CONFIGS --n-jobs ${SLURM_CPUS_PER_TASK:-1} \
    ${ROWS:+--rows $ROWS} ${TAG:+--tag $TAG}
if [ "${T4:-0}" = 1 ]; then $PY -u tests/t4_compare.py oracle/${SET}_O-A1_ours${TAG}.jsonl; fi

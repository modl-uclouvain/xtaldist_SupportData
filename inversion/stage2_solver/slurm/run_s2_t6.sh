#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/stage2_solver/logs/%x_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/stage2_solver/logs/%x_%j.err
# T6: pipeline smoke with --stage2_solver gm on the first 2 rows of eval cells CELLS (run_s2_recon.sh), then the T6
# check and the pipeline summary on its output (proves the summary runs; output in stage2_solver/results_eval_t6).
source /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/stage2_solver/slurm/env.sh
cd $INV
CELLS="${CELLS:-_c001 _c005}"
read -r -a CL <<< "$CELLS"
for i in "${!CL[@]}"; do
  S=eval CELLS="$CELLS" OUT=stage2_solver/results_eval_t6 LIMIT=2 SLURM_ARRAY_TASK_ID=$i \
    bash stage2_solver/slurm/run_s2_recon.sh
done
$PY -u stage2_solver/tests/t6_check.py stage2_solver/results_eval_t6 final_cc/rows/eval "${CL[@]}"
XTALDIST_INV=$INV $PY -u /path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/inversion/scripts/stage2_pipeline_summary_20261201.py \
  --b1 stage2_solver/results_eval_t6 --b2 none --b1-long none --out $S2/results_eval_t6/pipeline_summary_t6.json --force

#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/stage2_solver/logs/%x_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/stage2_solver/logs/%x_%j.err
# T5: off-switch identity. The final decoder's own recon command (final_cc/run_staged_cc.sh, no --stage2_solver) on the
# first 2 rows of eval cells CELLS, then tests/t5_compare.py against final_cc/results_eval_search (timings ignored).
source /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/stage2_solver/slurm/env.sh
cd $INV
export CACHE=common/cache/test_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5 IDX=final_cc/rows/eval \
       STATE=final_cc/state_eval STAGE=recon OUT=stage2_solver/results_eval_t5 LIMIT=2 CELLS="${CELLS:-_c001 _c005}"
read -r -a CL <<< "$CELLS"
for i in "${!CL[@]}"; do SLURM_ARRAY_TASK_ID=$i bash final_cc/run_staged_cc.sh; done
$PY -u stage2_solver/tests/t5_compare.py stage2_solver/results_eval_t5 final_cc/results_eval_search "${CL[@]}"

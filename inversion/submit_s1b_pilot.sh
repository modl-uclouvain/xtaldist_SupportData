#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --job-name=s1b_pilot
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/logs_i4/%x_%A_%a.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/logs_i4/%x_%A_%a.err
# Second pilot (COMPUTE_PLAN_20261121.md, 2026-11-24, approved): recon stage only, on the cached k = 50
# stages, recovered composition and cell, wide search, with
#   S1b  --exact_stop 1e-3 --extend_k 5 --no_refit --extend_exact_only
#   S2   --chem_scorer featuriser
#   T1   --timeout_s 600 --geom_budget_s 480
# Array task id = N (2..20); rows from eval_sets/s1b_pilot_k50 (select_pilot2.py). Resumable.
# OUT (default pipeline_results_paper_k50_s1bpilot), IDXDIR, LIMIT and PIPE for test runs.
set -euo pipefail
PYTHON=/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 JAX_PLATFORMS=cpu
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
N=$(printf %02d $SLURM_ARRAY_TASK_ID)
IDX=${IDXDIR:-eval_sets/s1b_pilot_k50}/test_s1bpilot_N$N.npy
[ -f $IDX ] || { echo "no pilot rows for N=$N"; exit 0; }
OUT=${OUT:-pipeline_results_paper_k50_s1bpilot}
$PYTHON -u ${PIPE:-eval_pipeline_pruned.py} \
  --nsg_checkpoint n_sg/checkpoints_n_sg_k50/best_model.pt \
  --wyckoff_checkpoint wyckoff/checkpoints_wyckoff_ranker_k50_kcurr/best_model.pt \
  --transport_checkpoint transport/checkpoints_transport_k50/best_model.pt \
  --test_cache common/cache/test_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5 \
  --top_n 5 --top_sg 5 --device cpu --lattice_threshold 0.05 --wyckoff_base 30 \
  --wyckoff_multiplier 10 --wyckoff_max 300 --wyckoff_temp 1.0 --top_k_reconstruct 25 \
  --n_show 0 --timeout_s 600 --geom_budget_s ${GEOM_BUDGET:-480} --composition_source recovered --stage recon \
  --state_dir pipeline_results_paper_k50/recon_strat_n50_recovered/N$N/state \
  --lattice_source recovered --wide_search \
  --exact_stop 1e-3 --extend_k 5 --no_refit --extend_exact_only --chem_scorer featuriser \
  --indices $IDX ${LIMIT:+--limit $LIMIT} \
  --save_dir $OUT/recon_strat_n50_recovered/N$N

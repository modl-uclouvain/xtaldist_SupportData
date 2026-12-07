#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:50:00
#SBATCH --job-name=t4_repeat
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/repeat_t4/logs/%x_%A_%a.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/repeat_t4/logs/%x_%A_%a.err
# T4 repeatability (REFEREE_RISK_TESTS_20261126.md): rerun the recon stage of the final retrieval configuration
# (identical flags to ../submit_final.sh with RETR=1, same resources: shared, 4 CPUs, 16G) on 100 of the 950 rows
# (rows/t4_N{NN}.npy, make_rows.py), reading the original stage state read-only
# (pipeline_results_paper_k50/recon_strat_n50_recovered/N{NN}/state; the recon stage never writes state).
# Array task id = N (2..20). OUT defaults to repeat_t4/results. Resumable per row (records.jsonl).
# Walltime: slowest N on these rows in the original run ~34 min (N17) + 30 % + model loading -> 50 min.
set -euo pipefail
PYTHON=/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 JAX_PLATFORMS=cpu
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
N=$(printf %02d $SLURM_ARRAY_TASK_ID)
IDX=repeat_t4/rows/t4_N$N.npy
OUT=${OUT:-repeat_t4/results}
$PYTHON -u eval_pipeline_pruned.py \
  --nsg_checkpoint n_sg/checkpoints_n_sg_k50/best_model.pt \
  --wyckoff_checkpoint wyckoff/checkpoints_wyckoff_ranker_k50_kcurr/best_model.pt \
  --transport_checkpoint transport/checkpoints_transport_k50/best_model.pt \
  --test_cache common/cache/test_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5 \
  --top_n 5 --top_sg 5 --device cpu --lattice_threshold 0.05 --wyckoff_base 30 \
  --wyckoff_multiplier 10 --wyckoff_max 300 --wyckoff_temp 1.0 --top_k_reconstruct 25 \
  --n_show 0 --timeout_s 900 --composition_source recovered --stage recon \
  --state_dir pipeline_results_paper_k50/recon_strat_n50_recovered/N$N/state \
  --lattice_source recovered --wide_search \
  --exact_stop 1e-3 --extend_k 5 --no_refit --extend_exact_only \
  --chem_scorer featuriser --retrieval_index common/cache/retrieval_index_k50.pkl \
  --indices $IDX ${LIMIT:+--limit $LIMIT} \
  --save_dir $OUT/N$N

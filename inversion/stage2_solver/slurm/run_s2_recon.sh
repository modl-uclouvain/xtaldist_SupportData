#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/stage2_solver/logs/%x_%A_%a.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/stage2_solver/logs/%x_%A_%a.err
# Recon stage of the final decoder with the stage-2 solver (B1 eval, B2 heldout, B1-long), GPU for MACE, 7 polish workers.
# Every flag as final_cc/run_staged_cc.sh (no retrieval), plus --stage2_solver gm. Task id -> cell of S (eval|heldout).
#   S       eval|heldout          OUT  output root (default stage2_solver/results_${S}_s2)
#   IDX     row-list prefix (default final_cc/rows/$S)   CELLS  space-separated cells (default final_cc/rows/${S}_cells.txt)
#   TIMEOUT per-row timeout (default 900; B1-long 3600)   LIMIT  rows per cell (tests)
source /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/stage2_solver/slurm/env.sh
gpu_env
cd $INV
: "${S:?}"
IDX=${IDX:-final_cc/rows/$S}; CELLS=${CELLS:-$(cat final_cc/rows/${S}_cells.txt)}; OUT=${OUT:-stage2_solver/results_${S}_s2}
read -r -a CL <<< "$CELLS"
C=${CL[$SLURM_ARRAY_TASK_ID]}
$PY -c "import numpy,sys; sys.exit(0 if len(numpy.load('${IDX}$C.npy')) else 1)" || { echo "empty $C"; exit 0; }
$PY -u eval_pipeline_pruned.py \
  --nsg_checkpoint n_sg/checkpoints_n_sg_k50/best_model.pt \
  --wyckoff_checkpoint wyckoff/checkpoints_wyckoff_ranker_k50_kcurr/best_model.pt \
  --transport_checkpoint transport/checkpoints_transport_k50/best_model.pt \
  --test_cache common/cache/test_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5 \
  --top_n 5 --top_sg 5 --device cpu --lattice_threshold 0.05 --wyckoff_base 30 \
  --wyckoff_multiplier 10 --wyckoff_max 300 --wyckoff_temp 1.0 --top_k_reconstruct 25 \
  --n_show 0 --timeout_s ${TIMEOUT:-900} --composition_source recovered --stage recon \
  --state_dir final_cc/state_$S/$C/state --lattice_source recovered --wide_search \
  --exact_stop 1e-3 --extend_k 5 --no_refit --extend_exact_only --chem_scorer featuriser --lattice_fixes --cell_check_either \
  --stage2_solver gm --s2_starts 32 --s2_mace_model small --s2_device cuda --s2_workers 7 \
  --indices ${IDX}$C.npy ${LIMIT:+--limit $LIMIT} --save_dir $OUT/$C

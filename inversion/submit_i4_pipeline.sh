#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --job-name=i4_pipeline
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/logs_i4/%x_%A_%a.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/logs_i4/%x_%A_%a.err
# I4 evaluation with the retrained (v20261117) models on the rebuilt test cache.
# MODE=ranking : eval_pipeline.py on SET (strat|rand), composition SOURCE (label|recovered)
# MODE=recon   : eval_pipeline_pruned.py, one array task per N (2..20) of the stratified set
# Walltime: set at submission from the debug timing (+30%). Recon is resumable (records.jsonl).
# Ranker: K-curriculum retrain (RANKER_TAG default _kcurr, 2026-11-20); the pre-fix ranker
# (RANKER_TAG= empty) trained only against 16 negatives. TAG suffixes the output directory
# (e.g. TAG=_debug). SET is strat_n50_seed0 or rand1000_seed1 for MODE=ranking.
# Staged recon (resource split): STAGE=nsg|rank with DEVICE=cuda on a GPU partition, STAGE=lattice|recon
# with DEVICE=cpu on a CPU partition (override --partition/--gres at submission); stages cache per-row
# state in <save_dir>/state and must run in the order nsg -> lattice -> rank -> recon.
# STATE_FROM=<results dir> makes a recon run read the cached stages of an earlier run (e.g. repeat
# reconstruction with another TIMEOUT into a new TAG without recomputing the GPU stages).
# LATTICE_SOURCE=recovered uses the R_ext-recovered cell for the coordinate fit; WIDE=1 widens the
# coordinate search (I-n, COMPUTE_PLAN 2026-11-22).
set -euo pipefail
PYTHON=/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python
OV=/path/to/xtaldist_workspace/conda_envs/cudnn98_overlay/nvidia/cudnn/lib
export LD_LIBRARY_PATH=$OV:${LD_LIBRARY_PATH:-}; export LD_PRELOAD=$OV/libcudnn.so.9
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
DEVICE=${DEVICE:-cuda}
if [ "$DEVICE" = cuda ]; then
  $PYTHON -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "no CUDA"; exit 1; }
fi
V=${V:-v20261117}   # v20261117: R_ext k=200 (MatterVial-832 composition); k50: R_ext k=50 (NMF-30 composition)
if [ "$V" = k50 ]; then
  TEST_CACHE=common/cache/test_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5
else
  TEST_CACHE=cache/test_full_mattervial_pca_d40_k200_klat200_compmattervial_${V}_cache.h5
fi
CKPT="--nsg_checkpoint n_sg/checkpoints_n_sg_$V/best_model.pt
  --wyckoff_checkpoint wyckoff/checkpoints_wyckoff_ranker_${V}${RANKER_TAG-_kcurr}/best_model.pt
  --transport_checkpoint transport/checkpoints_transport_$V/best_model.pt
  --test_cache $TEST_CACHE
  --top_n 5 --top_sg 5 --device $DEVICE"
OUT=pipeline_results_paper_${V}${TAG:-}
case "$MODE" in
  ranking)
    $PYTHON -u eval_pipeline.py $CKPT --top_wyckoff 30 --wyckoff_budget 750 --budget_temp 2.0 \
      --budget_min 3 --max_candidates 50000 --n_show 0 ${LIMIT:+--limit $LIMIT} \
      --indices eval_sets/test_${SET}.npy --composition_source $SOURCE \
      --save_dir $OUT/ranking_${SET}_${SOURCE} ;;
  recon)
    N=$(printf %02d $SLURM_ARRAY_TASK_ID)
    $PYTHON -u eval_pipeline_pruned.py $CKPT --lattice_threshold 0.05 --wyckoff_base 30 \
      --wyckoff_multiplier 10 --wyckoff_max 300 --wyckoff_temp 1.0 --top_k_reconstruct 25 \
      --n_show 0 --timeout_s ${TIMEOUT:-300} --composition_source $SOURCE --stage ${STAGE:-all} \
      ${STATE_FROM:+--state_dir ${STATE_FROM}/recon_strat_n50_${SOURCE}/N$N/state} \
      ${LATTICE_SOURCE:+--lattice_source $LATTICE_SOURCE} ${WIDE:+--wide_search} \
      --indices eval_sets/test_strat_n50_seed0_N$N.npy ${LIMIT:+--limit $LIMIT} \
      --save_dir $OUT/recon_strat_n50_${SOURCE}/N$N ;;
esac

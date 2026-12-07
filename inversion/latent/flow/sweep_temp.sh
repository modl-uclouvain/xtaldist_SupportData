#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/latent/flow/logs/%x_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/latent/flow/logs/%x_%j.err
# Sampling sweep (2026-11-27), decoder-independent checks only: temperature of the initial noise for the
# best-validation checkpoint (step 60k), and the last checkpoint (150k) at temperature 1. Outputs
# latent/l3/flow_<tag>/flow_diagnostics.json. The setting is fixed from these checks before any decoding.
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
OV=/path/to/xtaldist_workspace/conda_envs/cudnn98_overlay/nvidia/cudnn/lib
export LD_LIBRARY_PATH=$OV:${LD_LIBRARY_PATH:-}; export LD_PRELOAD=$OV/libcudnn.so.9
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:common:${PYTHONPATH:-}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python
for t in 1.0 0.8 0.6 0.4; do
  $PY -u latent/flow/r_flow.py sample --ckpt best.pt --temp $t --out-name flow_t$t --n-jobs 8
done
$PY -u latent/flow/r_flow.py sample --ckpt last.pt --temp 1.0 --out-name flow_last_t1.0 --n-jobs 8

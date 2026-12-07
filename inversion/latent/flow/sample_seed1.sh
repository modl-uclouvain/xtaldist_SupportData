#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/latent/flow/logs/%x_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/latent/flow/logs/%x_%j.err
# Derived from sweep_temp.sh. Sampling sweep (2026-11-27), decoder-independent checks only: temperature of the initial noise for the
# best-validation checkpoint (step 60k), and the last checkpoint (150k) at temperature 1. Outputs
# latent/l3/flow_<tag>/flow_diagnostics.json. The setting is fixed from these checks before any decoding.
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
OV=/path/to/xtaldist_workspace/conda_envs/cudnn98_overlay/nvidia/cudnn/lib
export LD_LIBRARY_PATH=$OV:${LD_LIBRARY_PATH:-}; export LD_PRELOAD=$OV/libcudnn.so.9
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:common:${PYTHONPATH:-}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python
# second sampling seed at the chosen setting (2026-11-28): T = 0.4, seed 1
$PY -u latent/flow/r_flow.py sample --ckpt best.pt --temp 0.4 --seed 1 --out-name flow_t0.4_s1 --n-jobs 8

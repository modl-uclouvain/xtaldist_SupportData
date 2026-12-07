#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=debug-gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=30G
#SBATCH --time=00:20:00
#SBATCH --job-name=t1_transp
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/heldout/oracle/logs/transport_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/heldout/oracle/logs/transport_%j.err
# T1 step 1: transport of the true Wyckoff candidate, 504 held-out-type rows (seconds on one GPU).
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/heldout/oracle
OV=/path/to/xtaldist_workspace/conda_envs/cudnn98_overlay/nvidia/cudnn/lib
export LD_LIBRARY_PATH=$OV:${LD_LIBRARY_PATH:-} LD_PRELOAD=$OV/libcudnn.so.9 JAX_PLATFORMS=cpu \
  PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src
PY=/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python
$PY -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "no CUDA"; exit 1; }
$PY -u t1_transport.py --device cuda

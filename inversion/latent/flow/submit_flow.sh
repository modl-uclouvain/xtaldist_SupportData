#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/latent/flow/logs/%x_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/latent/flow/logs/%x_%j.err
# Generative model over R_ext. Usage:
#   sbatch -p debug-gpu -t 00:30:00 -J flow_t submit_flow.sh train --steps 1000 --eval-every 250 --test
#   sbatch -p debug-gpu -t 00:30:00 -J flow_st submit_flow.sh sample --ckpt best_test.pt --per-n 4 --test
#   sbatch -p gpu -t <walltime> -J flow_train submit_flow.sh train
#   sbatch -p gpu -t 01:00:00 -J flow_sample submit_flow.sh sample
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
OV=/path/to/xtaldist_workspace/conda_envs/cudnn98_overlay/nvidia/cudnn/lib
export LD_LIBRARY_PATH=$OV:${LD_LIBRARY_PATH:-}; export LD_PRELOAD=$OV/libcudnn.so.9
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:common:${PYTHONPATH:-}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python -u latent/flow/r_flow.py "$@"

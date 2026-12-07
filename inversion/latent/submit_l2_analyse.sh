#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=01:00:00
#SBATCH --job-name=l2_analyse
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/logs_i4/%x_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/logs_i4/%x_%j.err
# L2 analysis with MACE-MP-0b3 energies (polymorph paths: ~100 decodes + 40 endpoints, single point + relaxation).
# Realistic ceiling ~30 min +30% -> 40 min, rounded to 1 h. Test: --export=ALL,RESULTS=latent/test_l2
set -euo pipefail
source /path/to/user_home/miniconda3/etc/profile.d/conda.sh
conda activate orb_env
module purge
module load EasyBuild/2024a CUDA/12.6.0 cuDNN/9.5.0.50-CUDA-12.6.0
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
export OMP_NUM_THREADS=8 JAX_PLATFORMS=cpu PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src
python -c 'import torch; print("cuda", torch.cuda.is_available())'
python -u latent/l2_analyse.py --results ${RESULTS:-latent/results_l2} --mace --device cuda

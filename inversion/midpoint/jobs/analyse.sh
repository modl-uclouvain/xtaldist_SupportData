#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=02:00:00
#SBATCH --job-name=mid_analyse
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/midpoint/logs/%x_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/midpoint/logs/%x_%j.err
# Midpoint pilot analysis (mid_analyse.py) of all seven configurations with MACE-MP-0b3 energies (GPU).
# Ceiling: ~7 x 60 polymorph decodes + 60 morph images + 40 endpoints, relaxations of <= 300 FIRE steps (~1 h) + 30 %.
set -euo pipefail
source /path/to/user_home/miniconda3/etc/profile.d/conda.sh; conda activate orb_env
module purge; module load EasyBuild/2024a CUDA/12.6.0 cuDNN/9.5.0.50-CUDA-12.6.0
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/midpoint
export OMP_NUM_THREADS=8 JAX_PLATFORMS=cpu PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src
python -c 'import torch; print("cuda", torch.cuda.is_available())'
python -u mid_analyse.py ${NOMACE:+} $([ -z "${NOMACE:-}" ] && echo "--mace --device cuda")

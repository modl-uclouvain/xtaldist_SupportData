#!/bin/bash
#SBATCH --job-name=e14_mace
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/e14_mace_%j.out
#SBATCH --error=logs/e14_mace_%j.err

# MACE-MP-0b3 energies for E14(a): 5k MP-20 eval + 3k train subsample
# (element-reference fit).  orb_env + A100 GPU.

set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python \
    e14_mace_energies.py --device cuda --n-train 3000

#!/bin/bash
#SBATCH --partition=debug-gpu
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=1:45:00
#SBATCH --job-name=nd_feat
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance/logs/feat_%j.out

set -euo pipefail
ND="/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance"
cd "$ND"
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /path/to/xtaldist_workspace/novelty_env/bin/python featurize_learned.py "$@"

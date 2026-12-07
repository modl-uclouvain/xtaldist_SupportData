#!/bin/bash
#SBATCH --job-name=b2_cftd_tf
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --output=logs/b2_tf_%j.out
#SBATCH --error=logs/b2_tf_%j.err

set -euo pipefail
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance
source /path/to/xtaldist_workspace/xtaldist_env/bin/activate

python b2_cftd_r_tf.py --n-train 10000 --n-calib 5000 --n-jobs 16

#!/bin/bash
#SBATCH --partition=debug
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=200G
#SBATCH --time=02:00:00
#SBATCH --job-name=gauss_feat
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance/logs/gauss_%j.out

set -euo pipefail
ND="/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance"
source /path/to/xtaldist_workspace/xtaldist_env/bin/activate
cd "$ND"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# a0-scaled g_Pettifor(5sigma) sidecars for every benchmark set
python gauss_featurize.py --n-jobs 120
echo "GAUSS_DONE"

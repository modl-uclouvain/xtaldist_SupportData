#!/bin/bash
#SBATCH --partition=shared
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=180G
#SBATCH --time=06:00:00
#SBATCH --job-name=nov_a0
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance/logs/nov_a0_%j.out

set -euo pipefail
ND="/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance"
source /path/to/xtaldist_workspace/xtaldist_env/bin/activate
cd "$ND"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# only the a0 cSUN novelty sweep was lost to the 2h debug wall
python b1_gensets_nov.py --scale a0 --n-jobs 56
echo "NOV_A0_DONE"

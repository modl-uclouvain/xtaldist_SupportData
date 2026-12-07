#!/bin/bash
#SBATCH --partition=debug
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=200G
#SBATCH --time=02:00:00
#SBATCH --job-name=rescore_n1
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance/logs/rescore_n1_%j.out

set -euo pipefail
ND="/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance"
source /path/to/xtaldist_workspace/xtaldist_env/bin/activate
cd "$ND"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# N1: TNovD corruption battery + cSUN battery + gen-set TNovD,
# faithful 5-block R (eucl + exact) and a0-Gaussian Rext
for s in lc a0; do
  python b1_rescore.py --scale $s --n-jobs 20
  python b1_gensets_tnovd.py --scale $s --n-jobs 8
  python b1_gensets_nov.py --scale $s --n-jobs 48
done
echo "N1_DONE"

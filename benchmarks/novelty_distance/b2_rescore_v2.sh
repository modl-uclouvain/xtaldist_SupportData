#!/bin/bash
#SBATCH --job-name=b2_rescore_v2
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --time=04:00:00
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --output=b2_rescore_v2_%j.log
#SBATCH --error=b2_rescore_v2_%j.err

set -euo pipefail
source /path/to/xtaldist_workspace/xtaldist_env/bin/activate

cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "=== b2_rescore --scale lc --out-tag _v2 ==="
python b2_rescore.py --scale lc --n-jobs 14 --out-tag _v2

echo "Done: output -> data/n2_cftd_r_mp20_lc_v2.json"

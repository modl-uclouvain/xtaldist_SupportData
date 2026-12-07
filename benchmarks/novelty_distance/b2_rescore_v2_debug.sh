#!/bin/bash
#SBATCH --job-name=b2_rescore_v2_dbg
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=20G
#SBATCH --time=02:00:00
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --output=b2_rescore_v2_debug_%j.log
#SBATCH --error=b2_rescore_v2_debug_%j.err

set -euo pipefail
source /path/to/xtaldist_workspace/xtaldist_env/bin/activate

cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

# Debug: run only the two new generator sets (by temporarily restricting glob via
# a wrapper; here we just run the full script but with fewer jobs and time limit)
echo "=== b2_rescore --scale lc --out-tag _debug ==="
python b2_rescore.py --scale lc --n-jobs 2 --out-tag _debug

echo "Done: check data/n2_cftd_r_mp20_lc_debug.json for xtalmet_mattergen, xtalmet_diffcsppp"

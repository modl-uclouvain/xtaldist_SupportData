#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=debug
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=14
#SBATCH --mem=60G
#SBATCH --job-name=n2_rescore

cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance

echo "=== N2 a0 ==="
/path/to/xtaldist_workspace/xtaldist_env/bin/python b2_rescore.py --scale a0 --n-jobs 14 2>&1
echo "=== N2 lc ==="
/path/to/xtaldist_workspace/xtaldist_env/bin/python b2_rescore.py --scale lc --n-jobs 14 2>&1
echo "=== DONE ==="

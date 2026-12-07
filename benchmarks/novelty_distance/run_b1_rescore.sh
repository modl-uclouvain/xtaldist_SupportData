#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=debug
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --job-name=b1_rescore

cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance

echo "=== a0 ==="
/path/to/xtaldist_workspace/xtaldist_env/bin/python b1_rescore.py --scale a0 --n-jobs 4 2>&1
echo "=== lc ==="
/path/to/xtaldist_workspace/xtaldist_env/bin/python b1_rescore.py --scale lc --n-jobs 4 2>&1
echo "=== DONE ==="

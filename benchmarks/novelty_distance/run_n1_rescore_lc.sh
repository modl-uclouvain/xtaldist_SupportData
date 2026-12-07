#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=debug
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --job-name=n1_rescore_lc

cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance

/path/to/xtaldist_workspace/xtaldist_env/bin/python b1_gensets_nov.py --scale lc --n-jobs 16 2>&1
echo "=== DONE ==="

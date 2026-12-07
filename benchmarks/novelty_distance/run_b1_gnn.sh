#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=debug
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=14
#SBATCH --mem=60G
#SBATCH --job-name=b1_gnn

cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance

echo "=== a0 ==="
/path/to/xtaldist_workspace/xtaldist_env/bin/python b1_gnn_tnovd.py --scale a0 --n-jobs 14 2>&1
echo "=== lc ==="
/path/to/xtaldist_workspace/xtaldist_env/bin/python b1_gnn_tnovd.py --scale lc --n-jobs 14 2>&1
echo "=== DONE ==="

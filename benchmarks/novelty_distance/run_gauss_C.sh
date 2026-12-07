#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=gauss_C
#SBATCH --cpus-per-task=40
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH --output=gauss_C_%j.log
#SBATCH --error=gauss_C_%j.err
set -euo pipefail
source /path/to/xtaldist_workspace/xtaldist_env/bin/activate
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python gauss_featurize.py --force --only collapse_0.00 collapse_0.10 collapse_0.20 collapse_0.30 collapse_0.40 collapse_0.50 collapse_0.60 collapse_0.70 collapse_0.80 collapse_0.90 collapse_1.00 equiv_iso equiv_sc mp20_test_5000 alex_mp20_val_8000 n5_pairs n6_db n6_queries_0.0_0.0 n6_queries_0.005_0.01 n6_queries_0.01_0.02 n6_queries_0.02_0.05 rescore_train_leak_0.10 rescore_train_leak_0.20 --n-jobs 36

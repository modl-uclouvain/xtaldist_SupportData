#!/bin/bash
#SBATCH --partition=shared
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=180G
#SBATCH --time=12:00:00
#SBATCH --job-name=e3_abl
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance/logs/e3_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance/logs/e3_%j.err

set -euo pipefail
ND="/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance"
source /path/to/xtaldist_workspace/xtaldist_env/bin/activate
cd "$ND"

# step 1: w_chem=0 f_R caches (plain-AMD / R_geo baselines)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python lc_refeaturize.py \
  --w-chem 0.0 --parts ref n3 n6 --n-jobs 30

# step 2: Coulomb eigenspectrum caches for the same sets
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python e3_block_ablation.py \
  --featurize --n-jobs 30

# step 3: score R_crys + leave-one-out + baselines, write
# data/n3_block_ablation_lc.json and data/n6_block_ablation_lc.json
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python e3_block_ablation.py --score

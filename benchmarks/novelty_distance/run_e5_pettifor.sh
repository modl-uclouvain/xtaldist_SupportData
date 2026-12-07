#!/bin/bash
#SBATCH --partition=shared
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --time=06:00:00
#SBATCH --job-name=e5_pett
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance/logs/e5_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance/logs/e5_%j.err

set -euo pipefail
ND="/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance"
source /path/to/xtaldist_workspace/xtaldist_env/bin/activate
cd "$ND"

# step 1: Pettifor-embedding f_R caches (ref sets + all gen_sets pkls,
# including gen_corrupt_*) -> n1_cache/mp20_k50_w0.5_pettifor_lc/
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python lc_refeaturize.py \
  --emb pettifor --parts ref gensets --n-jobs 30

# step 2: TNovD calibrations + corruption curves under the Pettifor R
# (also featurizes n1_rescore_cache_pettifor_lc/train_leak_* itself)
# -> data/n1_tnovd_r_mp20_pettifor_lc.json
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python b1_rescore.py \
  --scale lc --emb pettifor --n-jobs 16

# step 3: generator-set TNovD under the Pettifor calibrations
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python b1_gensets_tnovd.py \
  --scale lc --emb pettifor --n-jobs 16

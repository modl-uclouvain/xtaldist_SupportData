#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=gauss_B
#SBATCH --cpus-per-task=40
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH --output=gauss_B_%j.log
#SBATCH --error=gauss_B_%j.err
set -euo pipefail
source /path/to/xtaldist_workspace/xtaldist_env/bin/activate
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python gauss_featurize.py --force --only corrupt_sub_pettifor_0.70 corrupt_sub_pettifor_0.80 corrupt_sub_pettifor_0.90 corrupt_sub_pettifor_1.00 corrupt_sub_random_0.00 corrupt_sub_random_0.10 corrupt_sub_random_0.20 corrupt_sub_random_0.30 corrupt_sub_random_0.40 corrupt_sub_random_0.50 corrupt_sub_random_0.60 corrupt_sub_random_0.70 corrupt_sub_random_0.80 corrupt_sub_random_0.90 corrupt_sub_random_1.00 corrupt_supercell_0.00 corrupt_supercell_0.10 corrupt_supercell_0.20 corrupt_supercell_0.30 corrupt_supercell_0.40 corrupt_supercell_0.50 corrupt_supercell_0.60 corrupt_supercell_0.70 corrupt_supercell_0.80 corrupt_supercell_0.90 corrupt_supercell_1.00 corrupt_train_leak_0.00 corrupt_train_leak_0.10 corrupt_train_leak_0.20 corrupt_train_leak_0.30 corrupt_train_leak_0.40 corrupt_train_leak_0.50 corrupt_train_leak_0.60 corrupt_train_leak_0.70 corrupt_train_leak_0.80 corrupt_train_leak_0.90 corrupt_train_leak_1.00 gen_train gen_xtalmet_adit gen_xtalmet_cdvae gen_xtalmet_chemeleon gen_xtalmet_diffcsp --n-jobs 36

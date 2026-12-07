#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=gauss_A
#SBATCH --cpus-per-task=40
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH --output=gauss_A_%j.log
#SBATCH --error=gauss_A_%j.err
set -euo pipefail
source /path/to/xtaldist_workspace/xtaldist_env/bin/activate
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python gauss_featurize.py --force --only gen_calib gen_clean_test corrupt_gaussian_noise_0.00 corrupt_gaussian_noise_0.10 corrupt_gaussian_noise_0.20 corrupt_gaussian_noise_0.30 corrupt_gaussian_noise_0.40 corrupt_gaussian_noise_0.50 corrupt_gaussian_noise_0.60 corrupt_gaussian_noise_0.70 corrupt_gaussian_noise_0.80 corrupt_gaussian_noise_0.90 corrupt_gaussian_noise_1.00 corrupt_lattice_shear_0.00 corrupt_lattice_shear_0.10 corrupt_lattice_shear_0.20 corrupt_lattice_shear_0.30 corrupt_lattice_shear_0.40 corrupt_lattice_shear_0.50 corrupt_lattice_shear_0.60 corrupt_lattice_shear_0.70 corrupt_lattice_shear_0.80 corrupt_lattice_shear_0.90 corrupt_lattice_shear_1.00 corrupt_sub_group_0.00 corrupt_sub_group_0.10 corrupt_sub_group_0.20 corrupt_sub_group_0.30 corrupt_sub_group_0.40 corrupt_sub_group_0.50 corrupt_sub_group_0.60 corrupt_sub_group_0.70 corrupt_sub_group_0.80 corrupt_sub_group_0.90 corrupt_sub_group_1.00 corrupt_sub_pettifor_0.00 corrupt_sub_pettifor_0.10 corrupt_sub_pettifor_0.20 corrupt_sub_pettifor_0.30 corrupt_sub_pettifor_0.40 corrupt_sub_pettifor_0.50 corrupt_sub_pettifor_0.60 --n-jobs 36

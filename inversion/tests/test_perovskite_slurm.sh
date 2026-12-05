#!/bin/bash
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=0:30:00
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --output=test_perovskite_%j.out

echo "=== Perovskite Interpolation + Recovery Test ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Date: $(date)"
echo ""

source /path/to/user_home/miniconda3/etc/profile.d/conda.sh
conda activate orb_env

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export JAX_PLATFORMS=cpu

cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv

echo "Python: $(which python3)"
echo ""

# Single run at sigma_chem=0.1 — full verbose output with AMD vectors,
# structure details per stage, and error reduction plots.
# Run BOTH chem modes: multiplicity-averaged spatial order and chem-sorted.
#
# Embedding examples:
#   --embedding mattervial_pca --pca_dim 15           (default, global_mean h5)
#   --embedding mattervial                            (full MatterVial, no PCA)
#   --embedding mattervial_pca --pca_dim 15 \
#       --descriptor hull_mean                         (uses hull_mean_embeddings.h5)
#   --embedding mattervial_pca --pca_dim 15 \
#       --embedding_h5_path /path/to/custom_embeddings.h5
#   --embedding substitution
#   --embedding substitution_pca --pca_dim 15
python3 -u test_perovskite_interpolation.py --embedding mattervial_pca --pca_dim 40 --sigma_pos 0.02 --sigma_lat 0.02 \
    --sigma_chem 0.1 --chem_mode both

echo ""
echo "Test complete: $(date)"

#!/bin/bash
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=60G
#SBATCH --time=02:00:00
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --job-name=append_gauss
#SBATCH --output=append_gauss_%j.out

echo "=== Append Gaussian Descriptors ==="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Date: $(date)"
echo ""

source /path/to/user_home/miniconda3/etc/profile.d/conda.sh
conda activate orb_env

module purge
module load EasyBuild/2024a CUDA/12.6.0 cuDNN/9.5.0.50-CUDA-12.6.0
export OMP_NUM_THREADS=1; export MKL_NUM_THREADS=1; export NUMEXPR_NUM_THREADS=1; export VECLIB_MAXIMUM_THREADS=1

cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv

echo "Python: $(which python3)"
echo ""

DATA_DIR=data/alex_mp_20
CACHE_DIR=cache
COMMON_ARGS="--embedding mattervial_pca --pca_dim 40 --workers 64"

for SPLIT in train val test; do
    echo "--- Processing ${SPLIT} ---"
    python -u scripts/append_gaussian_descriptors.py \
        --parquet ${DATA_DIR}/${SPLIT}.parquet \
        --cache ${CACHE_DIR}/${SPLIT}_full_mattervial_pca_d40_k200_klat200_compmattervial_cache.h5 \
        ${COMMON_ARGS}
    echo "--- Done ${SPLIT} ---"
    echo ""
done

echo "All splits complete: $(date)"

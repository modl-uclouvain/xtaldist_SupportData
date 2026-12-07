#!/bin/bash
#SBATCH --job-name=ecu_feat
#SBATCH --partition=gpu
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=4:00:00
#SBATCH --output=logs/ecu_feat_%j.out

cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance

/path/to/xtaldist_workspace/ecumetric_env/bin/python featurize_ecumetric.py \
    --source pkl:data/n4_cache/alex_mp20_val_8000.pkl \
    --out data/features/b4_ecumetric.parquet --batch 64
echo "ECU_FEAT_DONE"

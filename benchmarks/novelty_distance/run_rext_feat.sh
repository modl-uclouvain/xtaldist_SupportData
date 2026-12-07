#!/bin/bash
#SBATCH --job-name=rext_feat
#SBATCH --partition=shared
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=logs/rext_feat_%j.out

cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance
mkdir -p logs

/path/to/xtaldist_workspace/xtaldist_env/bin/python rext_featurize.py --n-jobs 44
echo "REXT_FEAT_DONE"

#!/bin/bash
#SBATCH --job-name=rext_ref
#SBATCH --partition=shared
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --cpus-per-task=44
#SBATCH --mem=200G
#SBATCH --time=4:00:00
#SBATCH --output=logs/rext_ref_%j.out

cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance
source /path/to/xtaldist_workspace/xtaldist_env/bin/activate
python rext_featurize.py --n-jobs 44
echo "REXT_REF_DONE"

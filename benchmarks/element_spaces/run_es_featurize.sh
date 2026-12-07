#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=es_feat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# J3/J4: b15g featurisation of one form on the ten b15 sets (existing <set>.npz files are skipped).
# Usage: sbatch run_es_featurize.sh <FORM>
set -euo pipefail
source /path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/element_spaces/es_common.sh
use_novelty
echo "Start $(date) form=$1 cpus=$NJ"
python -u "$ES/b15g_element_spaces.py" featurize --form "$1" --n-jobs "$NJ"
echo "End $(date)"

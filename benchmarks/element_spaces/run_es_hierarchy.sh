#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=es_hier
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# J6: b15g hierarchy on the 872 b15b triplets (MatterVial near/far), all forms, paired family
# bootstrap, feature caches in data/n15g_hierarchy_parts -> data/n15g_hierarchy.json
set -euo pipefail
source /path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/element_spaces/es_common.sh
use_novelty
OUT=$REPO/benchmarks/novelty_distance/data/n15g_hierarchy.json
echo "Start $(date) cpus=$NJ"
run_unless_exists "$OUT" python -u "$ES/b15g_element_spaces.py" hierarchy --n-jobs "$NJ" --out "$OUT"
echo "End $(date)"

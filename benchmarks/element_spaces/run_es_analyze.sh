#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=es_analyze
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# J5: b15g analyze, all forms (F0 F1 F2 F9 + 15 early + 4 RX), primary and no_kr_xe masks, one part per
# (form, mask) in data/n15g_parts (resumable), paired bootstrap, -> data/n15g_formulations.json
set -euo pipefail
source /path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/element_spaces/es_common.sh
use_novelty
OUT=$REPO/benchmarks/novelty_distance/data/n15g_formulations.json
echo "Start $(date) cpus=$NJ"
run_unless_exists "$OUT" python -u "$ES/b15g_element_spaces.py" analyze --n-jobs "$NJ" --out "$OUT"
echo "End $(date)"

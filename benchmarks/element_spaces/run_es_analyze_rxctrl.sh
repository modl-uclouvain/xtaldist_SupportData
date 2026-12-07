#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=es_analyze_rxctrl
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# R_ext equal-dimension controls (2026-12-03, author request): analyze all forms including RXP4 RXP8 RXS4 RXS8,
# reusing the parts of data/n15g_parts (only new (form, mask) parts are computed if the masks are unchanged),
# -> data/n15g_formulations_rxctrl.json (the registered n15g_formulations.json is not touched).
set -euo pipefail
source /path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/element_spaces/es_common.sh
use_novelty
D=$REPO/benchmarks/novelty_distance/data
echo "Start $(date) cpus=$NJ"
run_unless_exists "$D/n15g_formulations_rxctrl.json" python -u "$ES/b15g_element_spaces.py" analyze --n-jobs "$NJ" \
  --parts-dir "$D/n15g_parts" --out "$D/n15g_formulations_rxctrl.json"
echo "End $(date)"

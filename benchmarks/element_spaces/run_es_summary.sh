#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=es_summary
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# J11: SI table data -> results/si_element_spaces.json
set -euo pipefail
source /path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/element_spaces/es_common.sh
use_xtaldist
run_unless_exists "$RESULTS/si_element_spaces.json" python -u "$ES/summarize_element_spaces.py"

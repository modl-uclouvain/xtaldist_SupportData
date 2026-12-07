#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=debug
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --job-name=elmd_t29
#SBATCH --output=elmd_t29_%j.out
#SBATCH --error=elmd_t29_%j.err
# T2: ElMD kNN regression on the main table's 29 properties -> results_table29/.
set -euo pipefail
source /path/to/xtaldist_workspace/xtaldist_env/bin/activate
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/jarvis/elmd_baseline
mkdir -p results_table29
python -u property_regression.py \
  --property_list ../../../collaborator/jarvis_evaluation/results/best_lambda_per_property.csv \
  --output-dir results_table29
python -u compute_summary.py --input results_table29/e6_ElMD_nmae_per_property.csv --output-dir results_table29
cat results_table29/e6_ElMD_mean_nmae.csv

#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=es_rq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# J9: RQ1-RQ4 on the 84 well-determined elements -> elemental_embeddings/phase10_gm_rq.json
set -euo pipefail
source /path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/element_spaces/es_common.sh
use_xtaldist
B=$REPO/benchmarks/elemental_embeddings_benchmarking
echo "Start $(date)"
run_unless_exists "$B/elemental_embeddings/phase10_gm_rq.json" python -u "$B/phase10_gm_element_spaces.py"
echo "End $(date)"

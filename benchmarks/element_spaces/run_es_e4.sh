#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=debug
#SBATCH --job-name=es_e4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=230G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# J10: E4 antistructure population test with the Gaussian block built from G4, G8, G4c, G8c instead
# of Pettifor, registered E4 arguments (job 16895542) -> results/e4_degeneracy_gm_<label>.json
set -euo pipefail
source /path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/element_spaces/es_common.sh
use_xtaldist
cd "$REPO/benchmarks/metric_properties"
declare -A KW=(
  [G4]='{"route": "net", "dim": 4, "centre": false}'
  [G8]='{"route": "net", "dim": 8, "centre": false}'
  [G4c]='{"route": "net", "dim": 4, "centre": true}'
  [G8c]='{"route": "net", "dim": 8, "centre": true}'
)
echo "Start $(date) cpus=$NJ"
for L in G4 G8 G4c G8c; do
  run_unless_exists "$RESULTS/e4_degeneracy_gm_$L.json" python -u e4_degeneracy.py \
      --splits train val test --k 100 --k-lat 100 --sm-tol 1e-5 --n-jobs "$NJ" \
      --gauss-embedding gm_element_space --emb-kwargs "${KW[$L]}" \
      --figures-dir "$RESULTS" --tag "_gm_$L"
done
echo "End $(date)"

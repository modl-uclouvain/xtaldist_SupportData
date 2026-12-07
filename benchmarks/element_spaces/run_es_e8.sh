#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --job-name=es_e8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# J7: e8 self-consistent hierarchy (late fusion, near/far chosen in the embedding under test) for
# G4 G8 G12 G8c C8 P8 S8 G8_raw, registered e8 settings, one tagged file each in results/
# (never the registered figures/e8_hierarchy*.json).
set -euo pipefail
source /path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/element_spaces/es_common.sh
use_xtaldist
cd "$REPO/benchmarks/metric_properties"
COMMON=(--splits train --n-families 100 --n-reps 3 --k 50 --n-boot 4000 --seed 23 --max-sites 12
        --skip-worked-example --n-jobs "$NJ" --figures-dir "$RESULTS")
declare -A ARGS=(
  [G4]="--embedding gm_element_space --gm-route net --gm-dim 4"
  [G8]="--embedding gm_element_space --gm-route net --gm-dim 8"
  [G12]="--embedding gm_element_space --gm-route net --gm-dim 12"
  [G8c]="--embedding gm_element_space --gm-route net --gm-dim 8 --gm-centre"
  [C8]="--embedding gm_element_space --gm-route comp --gm-dim 8"
  [P8]="--embedding mattervial_pca --pca-dim 8"
  [S8]="--embedding substitution_pca --pca-dim 8"
  [G8_raw]="--embedding gm_element_space_raw --gm-route net --gm-dim 8"
)
echo "Start $(date) cpus=$NJ"
for L in G4 G8 G12 G8c C8 P8 S8 G8_raw; do
  # shellcheck disable=SC2086
  run_unless_exists "$RESULTS/e8_hierarchy_gm_$L.json" python -u e8_hierarchy.py ${ARGS[$L]} "${COMMON[@]}" --tag "_gm_$L"
done
echo "End $(date)"

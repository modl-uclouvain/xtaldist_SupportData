#!/bin/bash
# Submit val, test, and train as separate jobs.
# Usage: bash submit_build_r_canonical_cache.sh [val|test|train|all]
# Default: all three splits.

SPLIT=${1:-all}
SCRIPTS_DIR=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/scripts
LOGS_DIR=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv

submit_split() {
  local split=$1
  local time=$2
  sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=rcan_${split}
#SBATCH --partition=shared
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=${time}
#SBATCH --output=${LOGS_DIR}/cache_rcan_${split}_%j.out
#SBATCH --error=${LOGS_DIR}/cache_rcan_${split}_%j.err

set -euo pipefail
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

source /path/to/xtaldist_workspace/xtaldist_env/bin/activate
cd ${SCRIPTS_DIR}

python build_r_canonical_cache.py --split ${split} --n-jobs 32 --chunk-size 10000
EOF
}

case "$SPLIT" in
  val)   submit_split val  02:00:00 ;;
  test)  submit_split test 02:00:00 ;;
  train) submit_split train 24:00:00 ;;
  all)
    submit_split val   02:00:00
    submit_split test  02:00:00
    submit_split train 24:00:00
    ;;
  *)
    echo "Usage: $0 [val|test|train|all]"; exit 1 ;;
esac

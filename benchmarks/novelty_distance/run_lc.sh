#!/bin/bash
#SBATCH --partition=shared
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=180G
#SBATCH --time=04:00:00
#SBATCH --job-name=lc_rescore
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance/logs/lc_%j.out

set -euo pipefail
ND="/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance"
source /path/to/xtaldist_workspace/xtaldist_env/bin/activate
cd "$ND"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

STEP="${1:-all}"
case "$STEP" in
  feat) python lc_refeaturize.py --n-jobs 30 ;;
  n1)   python b1_rescore.py --n-jobs 14 --scale lc ;;
  n2)   python b2_rescore.py --n-jobs 14 --scale lc ;;
  n4)   python b4_fps_stratification.py --n-jobs 16 --scale lc \
           --learned-features data/features/b4_learned.parquet ;;
  n6)   python b6_retrieval.py --n-jobs 16 --scale lc \
           --db-features data/features/b6_db.parquet \
           --query-feats-dir data/n6_cache/qfeats ;;
  n7)   python b7_mode_collapse.py --n-jobs 16 --scale lc ;;
  all)  python lc_refeaturize.py --n-jobs 30 && \
        python b1_rescore.py --n-jobs 14 --scale lc && \
        python b2_rescore.py --n-jobs 14 --scale lc ;;
  *) echo "unknown step $STEP"; exit 1 ;;
esac

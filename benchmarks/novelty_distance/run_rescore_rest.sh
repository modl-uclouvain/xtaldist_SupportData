#!/bin/bash
#SBATCH --partition=debug
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=200G
#SBATCH --time=02:00:00
#SBATCH --job-name=rescore_rest
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance/logs/rescore_rest_%j.out

set -euo pipefail
ND="/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance"
source /path/to/xtaldist_workspace/xtaldist_env/bin/activate
cd "$ND"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# N2 CFTD rescoring (all identity channels, joint aligned frames)
for s in lc a0; do
  python b2_rescore.py --scale $s --n-jobs 48
done

# N3 memorization AUCs (R side + learned on the aligned subset)
for s in lc a0; do
  python b3_rescore.py --scale $s
done

# N4 FPS stratification (f_R + learned incl. ecumetric)
for s in lc a0; do
  python b4_fps_stratification.py --n-jobs 48 --scale $s \
    --learned-features data/features/b4_learned_v2.parquet
done

# N5 polymorph-pair stability (parallel r_descriptor now incl. g-block)
for s in lc a0; do
  python b5_polymorph_stability.py --n-jobs 64 --scale $s \
    --mace-features data/features/t5_3_pairs.parquet
done

# N6 retrieval (f_R db + perturbed queries, learned incl. ecumetric)
for s in lc a0; do
  python b6_retrieval.py --n-jobs 48 --scale $s \
    --db-features data/features/b6_db_v2.parquet \
    --query-feats-dir data/n6_cache/qfeats_v2
done

# N7 mode collapse + chemical shift (eucl/exact transport costs)
for s in lc a0; do
  python b7_mode_collapse.py --n-jobs 24 --scale $s
done

# N8 throughput (f_R featurisation now includes the Gaussian block)
python b8_throughput.py
echo "REST_DONE"

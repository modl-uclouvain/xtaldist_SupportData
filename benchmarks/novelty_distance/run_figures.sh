#!/bin/bash
#SBATCH --partition=debug
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=01:00:00
#SBATCH --job-name=rescore_figs
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance/logs/figs_%j.out

set -euo pipefail
ND="/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance"
source /path/to/xtaldist_workspace/xtaldist_env/bin/activate
cd "$ND"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# b1_rescore rewrote curves without gnn columns — merge them back,
# then re-score gen_sets so gnn_* entries appear (cal must have gnn first)
for s in lc a0; do
  python b1_gnn_tnovd.py --scale $s --n-jobs 12
  python b1_gensets_tnovd.py --scale $s --n-jobs 8
done

for s in lc a0; do
  python plot_n1_figure.py --scale $s
  python plot_n2_figure.py --scale $s
  python plot_n1_novsweep.py --scale $s
done
echo "FIGS_DONE"

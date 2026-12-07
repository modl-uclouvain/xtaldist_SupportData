#!/bin/bash
#SBATCH --job-name=b2_rext
#SBATCH --partition=shared
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=180G
#SBATCH --time=6:00:00
#SBATCH --output=logs/b2_rext_%j.out

cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance
PY=/path/to/xtaldist_workspace/xtaldist_env/bin/python
set -e

for s in lc a0; do
  $PY b2_rescore.py --scale $s --n-jobs 28
done
for s in lc a0; do
  $PY plot_n1_figure.py --scale $s
  $PY plot_n2_figure.py --scale $s
  $PY plot_n1_novsweep.py --scale $s
done
echo "B2_REXT_DONE"

#!/bin/bash
#SBATCH --job-name=rext_rescore
#SBATCH --partition=shared
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=180G
#SBATCH --time=24:00:00
#SBATCH --output=logs/rext_rescore_%j.out

cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance
PY=/path/to/xtaldist_workspace/xtaldist_env/bin/python
set -e

# N1 TNovD with rext variants (merges into existing JSON, preserves nov_*/gen_sets)
for s in lc a0; do
  $PY b1_rescore.py --scale $s --n-jobs 24
  $PY b1_gnn_tnovd.py --scale $s --n-jobs 24
  $PY b1_gensets_tnovd.py --scale $s --n-jobs 12
  $PY b1_gensets_nov.py --scale $s --n-jobs 24
done

# N2 CFTD with rext variant
for s in lc a0; do
  $PY b2_rescore.py --scale $s --n-jobs 24
done

# figures
for s in lc a0; do
  $PY plot_n1_figure.py --scale $s
  $PY plot_n2_figure.py --scale $s
  $PY plot_n1_novsweep.py --scale $s
done
echo "ALL_DONE"

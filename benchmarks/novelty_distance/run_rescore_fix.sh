#!/bin/bash
#SBATCH --partition=shared
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=240G
#SBATCH --time=24:00:00
#SBATCH --job-name=nd_rescore_fix
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance/logs/rescore_fix_%j.out

set -euo pipefail
ND="/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance"
PY=/path/to/xtaldist_workspace/xtaldist_env/bin/python
cd "$ND"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

$PY b1_rescore.py --n-jobs 20 --scale a0
$PY b1_gnn_tnovd.py --n-jobs 16 --scale a0
$PY b1_gensets_tnovd.py --n-jobs 8 --scale a0
$PY b1_gensets_nov.py --n-jobs 32 --scale a0
$PY b1_gensets_tnovd.py --n-jobs 8 --scale lc
$PY b1_gensets_nov.py --n-jobs 32 --scale lc
$PY b2_rescore.py --n-jobs 24 --scale lc
$PY b2_rescore.py --n-jobs 24 --scale a0
echo ALL_DONE

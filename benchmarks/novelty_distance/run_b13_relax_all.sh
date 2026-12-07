#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=debug-gpu
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=02:00:00
#SBATCH --job-name=b13_relax_all
#SBATCH --output=logs/b13_relax_all_%j.out
#SBATCH --error=logs/b13_relax_all_%j.err
# N13: MACE-MP-0b3 relaxation of all 5,000 structures of test and of each generator (first 500 done
# by job 17082393). One 2 h piece; 8 processes (2 per GPU) share the 250-structure chunks via
# --rank/--nproc; resumable per chunk, chain pieces with --dependency=afterany.
# Measured (17082393): 0.3 s/structure (test), 1.2-2.5 s/structure (generators) on one process per GPU
# -> ~15.5 GPU-hours for the remaining 31,500.
set -uo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
source /path/to/xtaldist_workspace/novelty_env/bin/activate
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
cd "$HERE"
echo "Start: $(date)"
NP=8
for r in $(seq 0 $((NP-1))); do
  CUDA_VISIBLE_DEVICES=$((r % 4)) OMP_NUM_THREADS=4 python -u b13_energy.py --relax-n 5000 --rank $r --nproc $NP \
    > logs/b13_relax_all_${SLURM_JOB_ID}_r$r.log 2>&1 &
done
( sleep 300; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv ) &
wait
echo "End: $(date)"

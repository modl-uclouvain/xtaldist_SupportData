#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=debug-gpu
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=02:00:00
#SBATCH --job-name=b17_esen
#SBATCH --output=logs/b17_esen_%j.out
#SBATCH --error=logs/b17_esen_%j.err
# P3: relax the first 500 structures of test and of each generator with eSEN-30M-OMAT (esen_env),
# same FIRE + FrechetCellFilter settings as the MACE run; outputs data/n13_full<tag>/C_esen/.
# NP processes (2 per GPU) share the 250-structure chunks; resumable per chunk; chain 2 h pieces.
# Usage: sbatch run_b17_esen.sh [extra b13_energy.py args, e.g. --tag _test --limit 5 --relax-n 5]
set -uo pipefail
HERE="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
PY=/path/to/xtaldist_workspace/vibroml_runs/esen_env/bin/python
cd "$HERE"
NGPU=$(nvidia-smi -L | wc -l); NP=${NP:-$((2 * NGPU))}
echo "Start: $(date) NGPU=$NGPU NP=$NP $*"
for r in $(seq 0 $((NP-1))); do
  CUDA_VISIBLE_DEVICES=$((r % NGPU)) OMP_NUM_THREADS=4 $PY -u b13_energy.py --calc esen --no-sp \
    --out-subdir C_esen --relax-n 500 --rank $r --nproc $NP "$@" > logs/b17_esen_${SLURM_JOB_ID}_r$r.log 2>&1 &
done
( sleep 300; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv ) &
wait
echo "End: $(date)"

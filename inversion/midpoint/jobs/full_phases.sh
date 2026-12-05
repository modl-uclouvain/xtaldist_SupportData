#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --job-name=mid_phases
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/midpoint/logs/%x_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/midpoint/logs/%x_%j.err
# Full run, phases 1-3 (nsg GPU -> lattice on the 8 CPUs -> rank GPU + oracle Wyckoff + seeds for d) on the 150 rows.
# Resumable per row (rerun skips rows whose stage key exists).
set -euo pipefail
source /path/to/user_home/miniconda3/etc/profile.d/conda.sh; conda activate orb_env
export MODE=full
M=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/midpoint
T0=$(date +%s); el () { echo "[$(( $(date +%s) - T0 )) s] $*"; }
bash $M/jobs/phase1_gpu.sh; el phase1
SLURM_CPUS_PER_TASK=8 bash $M/jobs/phase2_cpu.sh; el phase2
bash $M/jobs/phase3_gpu.sh; el phase3

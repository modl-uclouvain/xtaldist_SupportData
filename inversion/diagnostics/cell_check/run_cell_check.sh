#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=1900
#SBATCH --time=00:30:00
#SBATCH --job-name=cellchk
#SBATCH --output=logs/cellchk_%j.out
#SBATCH --error=logs/cellchk_%j.err
# Cell-check control step 1 (diagnostic). Usage: sbatch run_cell_check.sh [--limit 20]
source /path/to/user_home/miniconda3/etc/profile.d/conda.sh; conda activate orb_env
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/inversion/diagnostics/cell_check
python cell_check.py --n-jobs 32 "$@"

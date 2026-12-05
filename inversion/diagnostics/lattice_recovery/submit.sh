#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --job-name=lattice_recovery
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/diagnostics/lattice_recovery/lat_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/diagnostics/lattice_recovery/lat_%j.err
# I-a: 2 x 67,506 find_mapping calls (~ms each) on 16 workers; unmeasured, ceiling 30 min.
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/diagnostics/lattice_recovery
/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python -u check_lattice_recovery.py --n-jobs 16

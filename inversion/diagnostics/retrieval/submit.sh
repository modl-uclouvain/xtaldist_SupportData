#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=shared
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=02:00:00
#SBATCH --job-name=inv_retrieval
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/diagnostics/retrieval/ret_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/diagnostics/retrieval/ret_%j.err
# I-j + I-k. Load 540k x 1439 float32 (3 GB) + z-score; NN for 1,950 queries (matmul, minutes);
# StructureMatcher on 1,950 pairs and on <= 5 same-formula candidates for 67,506 test rows
# (~0.02-0.1 s per fit, 32 workers). Unmeasured; ceiling 2 h.
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/diagnostics/retrieval
OMP_NUM_THREADS=8 /path/to/xtaldist_workspace/conda_envs/orb_env/bin/python -u inv_retrieval_overlap.py --n-jobs 32

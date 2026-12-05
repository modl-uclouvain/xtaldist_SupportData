#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=debug-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=00:40:00
#SBATCH --job-name=i4_stage_equiv
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/logs_i4/%x_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/logs_i4/%x_%j.err
# Equivalence test of the staged pipeline: the four stages in sequence (GPU stages on cuda, CPU stages
# with DEVICE=cpu) on the first 10 rows of N=4 and 5 rows of N=12, label composition; compared with
# the single-process debug records (pipeline_results_paper_v20261117_debug). Debug timing: N=4 12 s,
# N=12 43 s per structure -> ~6 min, ceiling 40 min.
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
for N in 4:10 12:5; do
  for ST in nsg:cuda lattice:cpu rank:cuda recon:cpu; do
    SLURM_ARRAY_TASK_ID=${N%%:*} LIMIT=${N##*:} STAGE=${ST%%:*} DEVICE=${ST##*:} MODE=recon SOURCE=label TAG=_stagetest \
      bash submit_i4_pipeline.sh 2>&1 | grep -vE "it/s|s/it|Warning" | tail -3
  done
done

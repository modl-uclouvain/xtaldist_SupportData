#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/logs_i4/uma_relax_%A_%a.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/logs_i4/uma_relax_%A_%a.err
# UMA relaxation stage of latent/uma_lemat.py; array index = chunk. NCH (number of chunks) and LIMIT via --export.
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
export OMP_NUM_THREADS=8
/path/to/xtaldist_workspace/vibroml_runs/04_envs_and_archives/uma_env/bin/python -u -W ignore latent/uma_lemat.py relax --chunk $SLURM_ARRAY_TASK_ID --n-chunks ${NCH:-16} --limit ${LIMIT:-0}

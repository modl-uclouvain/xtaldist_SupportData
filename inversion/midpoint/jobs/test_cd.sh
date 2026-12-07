#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=debug-gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=01:30:00
#SBATCH --job-name=mid_testcd
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/midpoint/logs/%x_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/midpoint/logs/%x_%j.err
# Re-test of strategies c and d after the change of the candidate-SG injection (3 test rows): rank, seeds, recon.
set -uo pipefail
source /path/to/user_home/miniconda3/etc/profile.d/conda.sh; conda activate orb_env
export MODE=test PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src JAX_PLATFORMS=cpu OMP_NUM_THREADS=1
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
source midpoint/jobs/cfg.sh
T0=$(date +%s); el () { echo "[$(( $(date +%s) - T0 )) s] $*"; }
setcfg m3c; STAGE=rank CELLS=$ALLC bash $RUN; el rank
(cd midpoint; $PY -u m3_build.py seeds --state ../$R3/st_c --out ../$SEEDS_D --n-jobs 8); el seeds
for d in c d; do for k in test0 test1 test2; do rm -f midpoint/test/m3/res_$d/$k/records.jsonl; done; done
CFGS="m3c m3d" CPT_PAR=1 bash midpoint/jobs/recon.sh; el recon
cd midpoint; python -u m3_project.py --rows 1,10,61 --out test/m3/proj --n-jobs 4 &
python -u m3_project.py --rows 1,61 --out test/proj_endpoint --endpoint-test --jitter 0.05 --n-jobs 2; wait; el proj
python -u mid_analyse.py --root $PWD/test --cfgs m2p,m2o,m3a,m3b,m3c,m3d,m3e; el analyse

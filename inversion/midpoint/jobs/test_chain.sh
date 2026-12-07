#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=debug-gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=02:00:00
#SBATCH --job-name=mid_test
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/midpoint/logs/%x_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/midpoint/logs/%x_%j.err
# Test chain on real data: prep (M2 image cache + encoder validation + M3 caches a/b), then phases 1-3 and the
# recon stage of all six decoding configurations on 3 rows (polymorph 0 t=0.5, polymorph 3 t=0.5, substitution 0
# t=0.5), and the projection (e) on the same rows plus the endpoint test.
set -uo pipefail
source /path/to/user_home/miniconda3/etc/profile.d/conda.sh; conda activate orb_env
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
M=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/midpoint
cd $M
T0=$(date +%s); el () { echo "[$(( $(date +%s) - T0 )) s] $*"; }
if [ ! -s m3/cache_b.h5 ]; then
  python -u m2_build.py build --n-jobs 8 || exit 1; el build
  python -u m2_build.py validate --n-jobs 8 --n-val 20 || exit 1; el validate
  python -u m3_build.py caches || exit 1; el caches
fi
python -c "
import numpy as np
np.save('m2/sets/m2_testall.npy', np.array([1, 10, 61]))
for j, r in enumerate([1, 10, 61]): np.save(f'm2/sets/m2_test{j}.npy', np.array([r]))
"
export MODE=test
bash jobs/phase1_gpu.sh; el phase1
SLURM_CPUS_PER_TASK=8 bash jobs/phase2_cpu.sh; el phase2
bash jobs/phase3_gpu.sh; el phase3
python -u m3_project.py --rows 1,10,61 --out test/m3/proj --n-jobs 4 &
python -u m3_project.py --rows 1,61 --out test/proj_endpoint --endpoint-test --jitter 0.05 --n-jobs 2 &
wait; el proj
CFGS="m2p m2o m3a" CPT_PAR=1 bash jobs/recon.sh; el recon1
CFGS="m3b m3c m3d" CPT_PAR=1 bash jobs/recon.sh; el recon2
python -u mid_analyse.py --root $M/test --cfgs m2p,m2o,m3a,m3b,m3c,m3d,m3e; el analyse

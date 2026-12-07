#!/bin/bash
# L3 decoding chain for one sampler: nsg (gpu) -> lattice (shared array, 11 cells N=2..12) -> rank (gpu) -> recon
# (shared array, retrieval on, final decoder) -> analysis + MACE (gpu). Usage:
#   bash latent/submit_l3_chain.sh <gauss|local> [dependency jobid] [LIMIT for tests] [partition suffix: test]
# Walltimes: nsg/rank ~10 min for 330 rows (L1: 880 rows in 11-20 min) -> 1 h; lattice ~5 min -> 1 h;
# recon <= 30 rows x 900 s = 7.5 h worst case per cell -> 8 h (L1/L2 cells finished in 0.2-2.7 h);
# analysis: SM novelty + 2 x 330 MACE relaxations ~1 h -> 2 h.
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
S=$1; DEP=${2:+-d afterok:$2}; LIM=${3:-}; T=${4:-}
CELLS=$(for n in $(seq 2 12); do printf "N%02d " $n; done)
export CACHE=latent/l3/$S/l3_cache.h5 PARQUET=latent/l3/$S/l3_gt.parquet IDX=latent/l3/$S/l3_ CELLS \
       STATE=latent/state_l3_$S$T RETR=1 LIMIT=$LIM
if [ -n "$T" ]; then GP="-p debug-gpu -t 00:30:00"; CP="-p debug -t 00:45:00"; ARR=0-1; RT=00:45:00
else GP="-p gpu -t 01:00:00"; CP="-p shared"; ARR=0-10; RT=08:00:00; fi
a=$(sbatch --parsable -J l3n_$S $GP --gpus=1 -c 8 --mem=60G $DEP --export=ALL,STAGE=nsg latent/run_staged.sh)
b=$(sbatch --parsable -J l3l_$S $CP -t 01:00:00 -c 4 --mem=16G --array=$ARR -d afterok:$a --export=ALL,STAGE=lattice latent/run_staged.sh)
c=$(sbatch --parsable -J l3k_$S $GP --gpus=1 -c 8 --mem=60G -d afterok:$b --export=ALL,STAGE=rank latent/run_staged.sh)
d=$(sbatch --parsable -J l3r_$S $CP -t $RT -c 4 --mem=16G --array=$ARR -d afterok:$c --export=ALL,STAGE=recon,OUT=latent/results_l3_$S$T latent/run_staged.sh)
if [ -n "$T" ]; then AP="-p debug-gpu -t 00:30:00"; else AP="-p gpu -t 02:00:00"; fi
e=$(sbatch --parsable -A YOUR_SLURM_ACCOUNT -J l3a_$S $AP --gpus=1 -c 8 --mem=60G -d afterany:$d \
    --wrap "source /path/to/user_home/miniconda3/etc/profile.d/conda.sh; conda activate orb_env; cd $PWD; \
            export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src JAX_PLATFORMS=cpu; \
            python -u latent/l3_analyse.py --sampler $S --results latent/results_l3_$S$T --mace --device cuda ${T:+--only-run}" \
    -o logs_i4/l3a_${S}${T}_%j.out -e logs_i4/l3a_${S}${T}_%j.err)
echo "$S: nsg $a lattice $b rank $c recon $d analyse $e"

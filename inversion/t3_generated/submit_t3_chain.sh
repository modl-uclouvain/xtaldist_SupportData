#!/bin/bash
# T3 decoding chain on the generated-crystal cache (t3_build.py output), final decoder, both configurations:
#   nsg (gpu) -> lattice (shared array, 57 cells = 3 generators x N 2..20) -> rank (gpu)
#   -> recon without retrieval (search) and with retrieval (retr), two shared arrays.
# Usage: bash t3_generated/submit_t3_chain.sh <data dir> [LIMIT for tests] [test]
#   test: bash t3_generated/submit_t3_chain.sh t3_generated/data 2 test   (debug partitions, cells 0-1)
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
D=$1; LIM=${2:-}; T=${3:-}
CELLS=$(for g in mattergen diffcsp chemeleon; do for n in $(seq 2 20); do printf "%s_N%02d " $g $n; done; done)
export CACHE=$D/t3_cache.h5 PARQUET=$D/t3_gt.parquet IDX=$D/sets/t3_ CELLS STATE=t3_generated/state$T LIMIT=$LIM
R=t3_generated/run_staged_t3.sh
if [ -n "$T" ]; then GP="-p debug-gpu -t 00:30:00"; CP="-p debug -t 00:30:00"; ARR=0-1; RT=00:45:00
else GP="-p gpu -t ${GPU_T:-01:00:00}"; CP="-p shared -t ${LAT_T:-01:00:00}"; ARR=0-56; RT=${REC_T:-04:00:00}; fi
a=$(sbatch --parsable -J t3_nsg$T $GP --gpus=1 -c 8 --mem=60G --export=ALL,STAGE=nsg,RETR=0 $R)
b=$(sbatch --parsable -J t3_lat$T $CP -c 4 --mem=16G --array=$ARR -d afterok:$a --export=ALL,STAGE=lattice,RETR=0 $R)
c=$(sbatch --parsable -J t3_rank$T $GP --gpus=1 -c 8 --mem=60G -d afterok:$b --export=ALL,STAGE=rank,RETR=0 $R)
d=$(sbatch --parsable -J t3_rec$T ${CP% -t*} -t $RT -c 4 --mem=16G --array=$ARR -d afterok:$c \
    --export=ALL,STAGE=recon,RETR=0,OUT=t3_generated/results_search$T $R)
e=$(sbatch --parsable -J t3_recr$T ${CP% -t*} -t $RT -c 4 --mem=16G --array=$ARR -d afterok:$c \
    --export=ALL,STAGE=recon,RETR=1,OUT=t3_generated/results_retr$T $R)
echo "nsg $a lattice $b rank $c recon_search $d recon_retr $e"

#!/bin/bash
# Full rerun of the final decoder (--lattice_fixes --cell_check_either) on one set, both configurations:
# nsg (gpu) -> lattice (shared array) -> rank (gpu) -> recon search + recon retrieval (shared arrays).
#   bash final_cc/submit_cc_chain.sh <eval|heldout|t3> [test]
# test: debug partitions, first 2 cells, LIMIT 2 rows per cell, separate state/results (suffix _test).
# Walltimes: nsg/rank 950 rows in ~6-11 min (lattice-fix rerun 17174648/50) -> 1 h; lattice <= 8 min per cell ->
# 30 min (test array) / one batch node, 32 cells at a time, <= 4 rounds x 8 min -> 1 h; recon 8 rows x 900 s = 2 h worst case + 30 % -> 2 h 40 min.
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
S=$1; T=${2:-}
CELLS=$(cat final_cc/rows/${S}_cells.txt)
export IDX=final_cc/rows/$S CELLS STATE=final_cc/state_$S${T:+_test}
case $S in
  t3) export CACHE=t3_generated/data/t3_cache.h5 PARQUET=t3_generated/data/t3_gt.parquet ;;
  *)  export CACHE=common/cache/test_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5 ;;
esac
NC=$(wc -w < final_cc/rows/${S}_cells.txt)
if [ -n "$T" ]; then
  export LIMIT=2 CELLS=$(echo $CELLS | cut -d' ' -f1-2); GP="-p debug-gpu -t 00:30:00"; CP="-p debug"; LT=00:30:00; RT=00:45:00; ARR=0-1
else
  GP="-p gpu -t 01:00:00"; CP="-p shared"; LT=00:30:00; RT=02:40:00; ARR=0-$((NC-1))
fi
R=final_cc/run_staged_cc.sh
a=$(sbatch --parsable -J cc_nsg_$S $GP --gpus=1 -c 8 --mem=60G --export=ALL,STAGE=nsg $R)
if [ -n "$T" ]; then
  b=$(sbatch --parsable -J cc_lat_$S $CP -t $LT -c 4 --mem=16G --array=$ARR -d afterok:$a --export=ALL,STAGE=lattice $R)
else  # one batch node (128 CPUs) for all cells: keeps the shared-partition queue below its 500-job limit
  b=$(sbatch --parsable -J cc_lat_$S -p batch -t 01:00:00 -N 1 -c 128 --mem=0 -d afterok:$a --export=ALL,STAGE=lattice_all $R)
fi
c=$(sbatch --parsable -J cc_rank_$S $GP --gpus=1 -c 8 --mem=60G -d afterok:$b --export=ALL,STAGE=rank $R)
d=$(sbatch --parsable -J cc_rec_$S $CP -t $RT -c 4 --mem=16G --array=$ARR -d afterok:$c \
    --export=ALL,STAGE=recon,OUT=final_cc/results_${S}_search$T $R)
e=$(sbatch --parsable -J cc_recr_$S $CP -t $RT -c 4 --mem=16G --array=$ARR -d afterok:$c \
    --export=ALL,STAGE=recon,RETR=1,OUT=final_cc/results_${S}_retr$T $R)
echo "$S${T:+ (test)}: nsg $a lattice $b rank $c recon-search $d recon-retr $e"

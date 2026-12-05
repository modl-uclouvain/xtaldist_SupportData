#!/bin/bash
# T2(b): broad-candidate decoding of the 252 unseen-type rows (41 chunks of <= 8 rows), retrieval on.
#   nsg (gpu) -> lattice (shared array) -> rank (gpu) -> recon (shared array), each afterok on the previous.
# Usage: bash heldout/wide/submit_wide_chain.sh [test]   (test: 2 chunks, LIMIT=2, debug partitions)
# Configuration chosen from T2(a): 5 N x 15 SG (true pair in grid for 81 % of unseen rows vs 60 % at 5 x 5),
# Wyckoff budget doubled (60 + 20 N, cap 600), 50 candidates reconstructed, 900 s per structure.
# Walltimes: nsg 41 chunks ~ 15 s each -> 30 min; lattice <= 8 rows x ~75 s -> 1 h; rank ~ 41 x 20 s -> 1 h;
# recon <= 8 rows x 900 s = 2 h worst case + start-up -> 2 h 40 min.
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
T=${1:-}
export CACHE=common/cache/test_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5 IDX=heldout/wide/rows/ \
       RETR=1 TOP_N=5 TOP_SG=15 WBASE=60 WMULT=20 WMAX=600 TOPK=50
if [ -n "$T" ]; then
  export CELLS="unseen_N02_c0 unseen_N12_c0" LIMIT=2 STATE=heldout/wide/test_state_515
  OUT=heldout/wide/test_results_515; GP="-p debug-gpu -t 00:30:00"; CP="-p debug"; ARR=0-1; LT=00:30:00; RT=01:00:00
else
  export CELLS="$(cat heldout/wide/rows/chunks.txt)" STATE=heldout/wide/state_515; unset LIMIT
  OUT=heldout/wide/results_515; GP="-p gpu -t 01:00:00"; CP="-p shared"; ARR=0-40; LT=01:00:00; RT=02:40:00
fi
R=heldout/wide/run_staged_wide.sh
a=$(sbatch --parsable -J t2n $GP -t 00:30:00 --gpus=1 -c 8 --mem=60G --export=ALL,STAGE=nsg $R)
b=$(sbatch --parsable -J t2l $CP -t $LT -c 4 --mem=16G --array=$ARR -d afterok:$a --export=ALL,STAGE=lattice $R)
c=$(sbatch --parsable -J t2k $GP --gpus=1 -c 8 --mem=60G -d afterok:$b --export=ALL,STAGE=rank $R)
d=$(sbatch --parsable -J t2r $CP -t $RT -c 4 --mem=16G --array=$ARR -d afterok:$c --export=ALL,STAGE=recon,OUT=$OUT $R)
echo "T2 wide: nsg $a lattice $b rank $c recon $d"

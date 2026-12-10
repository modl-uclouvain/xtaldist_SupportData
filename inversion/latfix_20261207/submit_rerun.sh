#!/bin/bash
# Submit the lattice-fix rerun chain (run_rerun.sh): nsg (GPU) -> lattice (CPU array) -> rank (GPU) ->
# search + retr (CPU arrays) and s2 (GPU array, solver).
#   bash latfix_20261207/submit_rerun.sh test   first cell only (3 rows), every stage, debug partitions
#   bash latfix_20261207/submit_rerun.sh full   all cells of rows/cells.txt (cells already done are skipped per row)
# Walltimes: nsg/rank 39 rows in minutes -> 30 min; lattice <= 8 min per cell -> 30 min; recon 3 rows x 900 s = 45 min
# worst case + 30 % -> 1 h; solver as recon plus MACE start-up -> 1 h 15 min.
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
#   SET=heldout|t3 bash ...  runs another set (default eval); t3 has no solver stage (as in the paper)
R=latfix_20261207/run_rerun.sh
export SET=${SET:-eval}
L=latfix_20261207; [ "$SET" != eval ] && L=$L/$SET
MODE=${1:?test|full}
if [ "$MODE" = test ]; then CELLS=$(cut -d" " -f1 $L/rows/cells.txt); else CELLS=$(cat $L/rows/cells.txt); fi
NC=$(wc -w <<< "$CELLS"); ARR=0-$((NC - 1))
export CELLS
sb () { sbatch --parsable --account=YOUR_SLURM_ACCOUNT "$@"; }
a=$(sb -J lf_nsg -p debug-gpu -t 00:30:00 --gpus=1 -c 8 --mem=60G --export=ALL,STAGE=nsg $R)
b=$(sb -J lf_lat -p debug -t 00:30:00 -c 4 --mem=16G --array=$ARR -d afterok:$a --export=ALL,STAGE=lattice $R)
c=$(sb -J lf_rank -p debug-gpu -t 00:30:00 --gpus=1 -c 8 --mem=60G -d afterok:$b --export=ALL,STAGE=rank $R)
if [ "$MODE" = test ]; then CP="-p debug"; GP="-p debug-gpu"; else CP="-p shared"; GP="-p gpu"; fi
d=$(sb -J lf_search $CP -t 01:00:00 -c 4 --mem=16G --array=$ARR -d afterok:$c --export=ALL,STAGE=search $R)
e=$(sb -J lf_retr $CP -t 01:00:00 -c 4 --mem=16G --array=$ARR -d afterok:$c --export=ALL,STAGE=retr $R)
f=none
[ "$SET" != t3 ] && f=$(sb -J lf_s2 $GP -t 02:00:00 --gpus=1 -c 8 --mem=60G --array=$ARR -d afterok:$c --export=ALL,STAGE=s2 $R)
echo "$SET $MODE: nsg $a lattice $b rank $c search $d retr $e s2 $f" | tee -a latfix_20261207/JOBS.txt

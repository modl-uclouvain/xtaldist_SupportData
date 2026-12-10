#!/bin/bash
# Lattice-recovery rerun of one sampled set (prep_flow_rerun.py output in latfix_20261207/flow/<SET>/), with the
# settings of the paper runs: latent/run_staged.sh, final decoder flags, 10 rows per cell, 900 s per row.
#   SET=<l3 set> D=alex|A|B bash latfix_20261207/submit_flow_rerun.sh <test|full>
#   D=alex  Alex-MP-20 decoder (flow_t0.4 sets);  D=A  MP-20 decoder (checkpoints and index of
#   latent/mp20_jobs/mp20_stage.sh);  D=B  Alex-MP-20 decoder on the MP-20 flow sets (as mp20_stage.sh D=B).
# Stages: nsg (GPU) -> lattice (CPU array) -> rank (GPU) -> recon search, retr, pure_search, pure_retr (CPU arrays;
# pure = --pure_chemistry, same state, as reports/v6/SUBMIT_generators.sh and SUBMIT_mp20.sh).
# Outputs: latfix_20261207/flow/<SET>/state_<D>, results_<D>_<cfg>. Resumable per row.
# Walltimes as the paper runs: nsg/rank 1 h, lattice 30 min, recon 10 rows x 900 s = 2.5 h + 30 % -> 3 h 15.
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
: "${SET:?}" "${D:?}"
MODE=${1:?test|full}
L=latfix_20261207/flow/$SET
R=latent/run_staged.sh
export CACHE=$L/l3_cache_latfix.h5 PARQUET=latent/l3/$SET/l3_gt.parquet IDX=$L/rows/c STATE=$L/state_$D
export CELLS=$(cat $L/cells.txt)
if [ "$D" = A ]; then
  export NSG_CKPT=n_sg/checkpoints_n_sg_k50_mp20/best_model.pt WYC_CKPT=wyckoff/checkpoints_wyckoff_ranker_k50_kcurr_mp20/best_model.pt \
         TR_CKPT=transport/checkpoints_transport_k50_mp20/best_model.pt RETR_INDEX=common/cache/retrieval_index_k50_mp20.pkl
fi
BASE="--lattice_fixes --cell_check_either"
NC=$(wc -w <<< "$CELLS"); ARR=0-$((NC - 1))
if [ "$MODE" = test ]; then
  export LIMIT=2 CELLS=$(cut -d" " -f1 $L/cells.txt); ARR=0
  GP="-p debug-gpu -t 00:30:00"; CP="-p debug"; RT=00:45:00
else
  GP="-p gpu -t 01:00:00"; CP="-p shared"; RT=03:15:00
fi
SUF=""; if [ "$MODE" = test ]; then SUF=_test; fi
sb () { sbatch --parsable --account=YOUR_SLURM_ACCOUNT "$@"; }
G="--gpus=1 -c 8 --mem=60G"; C="-c 4 --mem=16G"
a=$(sb -J lff_nsg $GP $G --export=ALL,STAGE=nsg,DECODER_FLAGS="$BASE" $R)
b=$(sb -J lff_lat $CP -t 00:30:00 $C --array=$ARR -d afterok:$a --export=ALL,STAGE=lattice,DECODER_FLAGS="$BASE" $R)
c=$(sb -J lff_rank $GP $G -d afterok:$b --export=ALL,STAGE=rank,DECODER_FLAGS="$BASE" $R)
out="$SET $D $MODE: nsg $a lattice $b rank $c"
for cfg in ${CFGS:-search retr pure_search pure_retr}; do  # CFGS: subset (2026-12-09, gauss660: search retr)
  RF=0; [[ $cfg == *retr ]] && RF=1
  FL="$BASE"; [[ $cfg == pure_* ]] && FL="$BASE --pure_chemistry"
  j=$(sb -J lff_rec_$cfg $CP -t $RT $C --array=$ARR -d afterok:$c \
      --export=ALL,STAGE=recon,RETR=$RF,DECODER_FLAGS="$FL",OUT=$L/results_${D}_$cfg$SUF $R)
  out="$out $cfg $j"
done
echo "$out" | tee -a latfix_20261207/JOBS.txt

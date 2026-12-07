#!/bin/bash
# Latent-space tests with the final decoder (--lattice_fixes --cell_check_either; 2026-11-26), so that every decoded
# number in the paper uses the same decoder. Separate state and result directories (suffix _final); earlier runs
# are kept.
#   bash latent/submit_latent_final.sh <l1|l2|gauss|local|flow> [test]
#   l1     noise test, 4 sigma x 11 N (retrieval, as in the paper)       run_l1.sh  -> latent/results_l1_final
#   l2     straight-line interpolation, 10 chunks (retrieval)             run_l2.sh  -> latent/results_l2_final
#                                                                         analysis   -> latent/l2/l2_analysis_final.csv
#   gauss | local | flow | flow_t<T>   sampled vectors (latent/l3/<s>/), cells of 10 rows, search and retrieval configurations,
#          run_staged.sh -> latent/results_<s>_final_{search,retr}; analysis + MACE -> latent/l3/<s>/l3_summary_final_<cfg>.json
# CELLS_SUB="00 06 ...": decode only these cells (subset run; analysis restricted to rows that were run).
# RETR0=1 (l1, l2): coordinate search alone; outputs with suffix _search.
# FROM=recon: submit only the reconstruction and analysis steps (state of the earlier stages present).
# test: debug partitions, 2 cells x 2 rows. Walltimes: nsg/rank 1 h; lattice 30 min; recon: L1/L2 cells 20-25 rows
# finished in <= 5 h before (5 h limit) -> 6 h 30; sampler cells 10 rows x 900 s = 2.5 h + 30 % -> 3 h 15.
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
S=$1; T=${2:-}
export DECODER_FLAGS="--lattice_fixes --cell_check_either"
PY=/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python
G="--gpus=1 -c 8 --mem=60G"; C="-c 4 --mem=16G"
if [ -n "$T" ]; then GP="-p debug-gpu -t 00:30:00"; CP="-p debug"; LT=00:30:00; RT=00:45:00; AP="-p debug-gpu -t 00:30:00"
else GP="-p debug-gpu -t 01:00:00"; CP="-p shared"; LT=00:30:00; AP="-p debug-gpu -t 01:00:00"; fi  # short GPU steps: debug-gpu
ANA="source /path/to/user_home/miniconda3/etc/profile.d/conda.sh; conda activate orb_env; cd $PWD; \
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src JAX_PLATFORMS=cpu; "
case $S in
l1|l2)
  R=latent/run_$S.sh; export OUTROOT=latent/results_${S}_final${RETR0:+_search}$T
  [ -n "${RETR0:-}" ] && export RETR=0
  if [ $S = l1 ]; then NT=44; [ -n "$T" ] && export SIGMAS="0.03" N_LIST="6 12" LIMIT=2 && NT=2
  else NT=10; [ -n "$T" ] && export CHUNKS="0 9" LIMIT=2 && NT=2; fi
  [ -z "$T" ] && RT=06:30:00
  a=$(sbatch --parsable -J ${S}f_nsg $GP $G --export=ALL,STAGE=nsg $R)
  b=$(sbatch --parsable -J ${S}f_lat $CP -t $LT $C --array=0-$((NT-1)) -d afterok:$a --export=ALL,STAGE=lattice $R)
  c=$(sbatch --parsable -J ${S}f_rank $GP $G -d afterok:$b --export=ALL,STAGE=rank $R)
  d=$(sbatch --parsable -J ${S}f_rec $CP -t $RT $C --array=0-$((NT-1)) -d afterok:$c --export=ALL,STAGE=recon $R)
  e=""
  if [ $S = l2 ]; then
    e=$(sbatch --parsable -A YOUR_SLURM_ACCOUNT -J l2f_an${RETR0:+_s} $AP $G -d afterany:$d -o logs_i4/l2f_an${T}_%j.out -e logs_i4/l2f_an${T}_%j.err \
        --wrap "$ANA python -u latent/l2_analyse.py --results $OUTROOT --mace --device cuda --out latent/l2/l2_analysis_final${RETR0:+_search}$T.csv")
  fi
  echo "$S$T: nsg $a lattice $b rank $c recon $d analysis $e" ;;
gauss*|local*|flow|flow_t*)
  D=latent/l3/$S; mkdir -p $D/cells_final
  $PY - <<PY
import numpy as np, pandas as pd
r = pd.read_csv("$D/l3_rows.csv").sort_values(["N", "row"])["row"].to_numpy()
for i in range(0, len(r), 10):
    np.save(f"$D/cells_final/c{i // 10:02d}.npy", np.sort(r[i:i + 10]))
PY
  NC=$(ls $D/cells_final/c*.npy | wc -l)
  export CACHE=$D/l3_cache.h5 PARQUET=$D/l3_gt.parquet IDX=$D/cells_final/c STATE=latent/state_${S}_final$T
  export CELLS=$(for i in $(seq 0 $((NC-1))); do printf "%02d " $i; done)
  ARR=0-$((NC-1)); [ -z "$T" ] && RT=03:15:00
  SUB=""; if [ -n "${CELLS_SUB:-}" ]; then export CELLS="$CELLS_SUB"; ARR=0-$(( $(wc -w <<< "$CELLS") - 1 )); SUB=1; fi
  if [ -n "$T" ]; then export LIMIT=2 CELLS="00 $(printf %02d $((NC-1)))"; ARR=0-1; fi
  R=latent/run_staged.sh
  if [ "${FROM:-}" = recon ]; then  # earlier stages already done (state present)
    DEP=""; echo "$S$T: recon only"
  else
    a=$(sbatch --parsable -J ${S}f_nsg $GP $G --export=ALL,STAGE=nsg $R)
    b=$(sbatch --parsable -J ${S}f_lat $CP -t $LT $C --array=$ARR -d afterok:$a --export=ALL,STAGE=lattice $R)
    c=$(sbatch --parsable -J ${S}f_rank $GP $G -d afterok:$b --export=ALL,STAGE=rank $R)
    DEP="-d afterok:$c"; echo "$S$T: nsg $a lattice $b rank $c"
  fi
  for cfg in search retr; do
    RF=0; [ $cfg = retr ] && RF=1
    d=$(sbatch --parsable -J ${S}f_rec_$cfg $CP -t $RT $C --array=$ARR $DEP \
        --export=ALL,STAGE=recon,RETR=$RF,OUT=latent/results_${S}_final_$cfg$T $R)
    e=$(sbatch --parsable -A YOUR_SLURM_ACCOUNT -J ${S}f_an_$cfg $AP $G -d afterany:$d -o logs_i4/${S}f_an_$cfg${T}_%j.out \
        -e logs_i4/${S}f_an_$cfg${T}_%j.err --wrap "$ANA python -u latent/l3_analyse.py --sampler $S \
        --results latent/results_${S}_final_$cfg$T --mace --device cuda --tag _final_$cfg$T ${T:+--only-run} ${SUB:+--only-run}")
    echo "  $cfg: recon $d analysis $e"
  done ;;
*) echo "unknown set $S"; exit 1 ;;
esac

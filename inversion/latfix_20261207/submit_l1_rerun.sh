#!/bin/bash
# Lattice-recovery rerun of the noise test (prep_l1_rerun.py output in latfix_20261207/l1/), with the settings of the
# paper runs (latent/run_l1.sh, final decoder flags, latent/submit_latent_final.sh l1): one chain per noise level and
# configuration, retrieval (as the paper's table) and search only (RETR=0).
#   bash latfix_20261207/submit_l1_rerun.sh <test|full>
# Outputs: latfix_20261207/l1/results_{retr,search}/sigma<s>/N<NN>. Walltimes as the paper runs (recon 6 h 30).
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
MODE=${1:?test|full}
R=latent/run_l1.sh; L=latfix_20261207/l1
export DECODER_FLAGS="--lattice_fixes --cell_check_either" CACHE_DIR=$L
sb () { sbatch --parsable --account=YOUR_SLURM_ACCOUNT "$@"; }
G="--gpus=1 -c 8 --mem=60G"; C="-c 4 --mem=16G"
if [ "$MODE" = test ]; then SIGS="0.03"; GP="-p debug-gpu -t 00:30:00"; CP="-p debug"; RT=00:45:00; export LIMIT=2 N_LIST="6 12"; NA=1
else SIGS="0.0 0.01 0.03 0.1"; GP="-p gpu -t 01:00:00"; CP="-p shared"; RT=06:30:00; NA=10; fi
for s in $SIGS; do
  for cfg in retr search; do
    RF=1; [ $cfg = search ] && RF=0
    SUF=""; if [ "$MODE" = test ]; then SUF=_test; fi
    E="ALL,SIGMAS=$s,IDX_DIR=$L/sigma$s,RETR=$RF,OUTROOT=$L/results_${cfg}$SUF"
    a=$(sb -J lfl_nsg $GP $G --export=$E,STAGE=nsg $R)
    b=$(sb -J lfl_lat $CP -t 00:30:00 $C --array=0-$NA -d afterok:$a --export=$E,STAGE=lattice $R)
    c=$(sb -J lfl_rank $GP $G -d afterok:$b --export=$E,STAGE=rank $R)
    d=$(sb -J lfl_rec $CP -t $RT $C --array=0-$NA -d afterok:$c --export=$E,STAGE=recon $R)
    echo "l1 $MODE sigma $s $cfg: nsg $a lattice $b rank $c recon $d" | tee -a $L/../JOBS.txt
  done
done

#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
# ${SET:-gauss660} after its decode rerun: add to the flow overlay (STAGE=overlay, CPU), then l3_analyse_reuse.py for
# final_search and final_retr (STAGE=analyse, GPU), as run_flow_analysis.sh.
set -euo pipefail
I=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
source /path/to/user_home/miniconda3/etc/profile.d/conda.sh; conda activate orb_env
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu
case $STAGE in
  overlay) cd $I; python -u latfix_20261207/add_set_overlay.py ${SET:-gauss660} ;;
  analyse)
    cd $I/latfix_20261207/flow_inv
    python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "no CUDA"; exit 1; }
    for c in search retr; do
      python -u -W ignore latent/l3_analyse_reuse.py --sampler ${SET:-gauss660} --results latent/results_${SET:-gauss660}_final_$c \
        --reuse $I/latent/l3/${SET:-gauss660}/l3_analysis_final_$c.csv --changed $I/latfix_20261207/flow/${SET:-gauss660}/rows/rerun_rows.json \
        --tag _final_$c --mace --device cuda
    done ;;
esac

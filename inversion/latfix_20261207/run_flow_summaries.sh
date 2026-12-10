#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
# Generation summaries (Table 5, generation paragraph, sampler comparison, reward signals) on one run directory, in
# the order of the original assembly (2026-12-10). MODE=control: the original run directory xtaldist_inv into
# inversion/results/20261210_control (must reproduce the registered 20261127 / 20261201 files); MODE=new: the flow
# overlay latfix_20261207/flow_inv into inversion/results/20261210.
set -uo pipefail
DEV=/path/to/xtaldist_workspace/xtaldist_development
REPO=$DEV/xtaldist-dev
if [[ $MODE == control ]]; then INV=$DEV/xtaldist_inv; OUT=$REPO/inversion/results/20261210_control
else INV=$DEV/xtaldist_inv/latfix_20261207/flow_inv; OUT=$REPO/inversion/results/20261210; fi
mkdir -p $OUT
source /path/to/user_home/miniconda3/etc/profile.d/conda.sh; conda activate orb_env
export GC_REGISTERED=$OUT/latent_sampling_summary_660.json XTALDIST_INV=$INV PYTHONPATH=$REPO/src OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu XTALDIST_REPO=$REPO
NJ=${SLURM_CPUS_PER_TASK:-8}
step () { echo "=== $1 $(date +%T)"; }
cd $REPO/inversion
step latent_sampling; python -W ignore scripts/latent_sampling_summary_20261127.py $OUT/latent_sampling_summary_660.json \
  gauss660 local660 flow_t0.4 flow_t0.4_s1 flow_t0.4+flow_t0.4_s1 || echo "FAILED latent_sampling"
step generator_comparison; python -W ignore scripts/generator_comparison_summary_20261201.py $OUT/generator_comparison.json \
  --registered $OUT/latent_sampling_summary_660.json --pure --ss || echo "FAILED generator_comparison"
step ext; python -W ignore scripts/generator_ext_summary_20261204.py $OUT/generator_comparison.json \
  --sets chemeleon2_mp20 chemeleon2_alex mattergen_alex mattergen_mp20_ours || echo "FAILED ext"
cd $INV
step mp20_t0.4; python -W ignore latent/mp20_score.py summary $OUT/generator_comparison.json --sets flow_mp20_t0.4 flow_mp20_t0.4_s1 || echo "FAILED mp20_t0.4"
step mp20_t0.6; python -W ignore latent/mp20_score.py summary $OUT/generator_comparison.json --sets flow_mp20_t0.6 flow_mp20_t0.6_s1 --key-suffix _t0.6 || echo "FAILED mp20_t0.6"
step mp20_t0.4_pure; python -W ignore latent/mp20_score.py summary $OUT/generator_comparison.json --sets flow_mp20_t0.4 flow_mp20_t0.4_s1 --dec-suffix _pure --key-suffix _pure || echo "FAILED mp20_t0.4_pure"
step mp20_t0.6_pure; python -W ignore latent/mp20_score.py summary $OUT/generator_comparison.json --sets flow_mp20_t0.6 flow_mp20_t0.6_s1 --dec-suffix _pure --key-suffix _t0.6_pure || echo "FAILED mp20_t0.6_pure"
cd $REPO/inversion
step table5; T5_DIR=$OUT python -W ignore scripts/table5_criteria_20261205.py > $OUT/table5_criteria.md || echo "FAILED table5"
step breakdown; python -W ignore scripts/generator_conditional_breakdown_20261207.py $OUT/generator_conditional_breakdown.json || echo "FAILED breakdown"
step reward; RS_L3=$INV/latent/l3 RS_OUT=$OUT/generator_reward_signals.json python -W ignore scripts/generator_reward_signals_20261205.py || echo "FAILED reward"
conda deactivate; source /path/to/xtaldist_workspace/novelty_env/bin/activate
step amd; python -W ignore scripts/generator_reward_signals_amd_20261208.py $OUT/generator_reward_signals_amd.json --n-jobs $NJ || echo "FAILED amd"
echo "=== done $(date)"

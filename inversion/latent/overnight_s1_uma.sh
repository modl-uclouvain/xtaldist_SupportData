#!/bin/bash
# Overnight chain (2026-11-28), run detached (setsid nohup) so that it does not depend on any interactive session:
#   1. wait for the seed-1 generator sample (job 17187576) -> latent/l3/flow_t0.4_s1/
#   2. decode it with the final decoder, search and retrieval (latent/submit_latent_final.sh flow_t0.4_s1)
#   3. after the retrieval analysis: LeMat novelty + UMA reference phases for the four sets (CPU, shared)
#   4. UMA relaxation, 16 chunks (GPU array, gpu partition)
#   5. UMA hull + summary; sampler summary with seed 1 -> results_660_s1 JSON (CPU)
# Log: logs_i4/overnight_s1_uma.log
set -u
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
LOG=logs_i4/overnight_s1_uma.log
say() { echo "[$(date '+%F %T')] $*" >> $LOG; }
XENV="source /path/to/xtaldist_workspace/xtaldist_env/bin/activate"
OENV="source /path/to/user_home/miniconda3/etc/profile.d/conda.sh; conda activate orb_env"
SETS="flow_t0.4 local660 gauss660 flow_t0.4_s1"

say "waiting for sampling job 17187576"
while squeue -h -j 17187576 2>/dev/null | grep -q .; do sleep 60; done
if [ ! -f latent/l3/flow_t0.4_s1/l3_rows.csv ]; then say "ERROR: no seed-1 sample; stopping"; exit 1; fi
say "sample present; submitting decode"
bash latent/submit_latent_final.sh flow_t0.4_s1 > logs_i4/submit_flow_s1.log 2>&1
cat logs_i4/submit_flow_s1.log >> $LOG
AN_S=$(awk '/search: recon/ {print $NF}' logs_i4/submit_flow_s1.log)
AN_R=$(awk '/retr: recon/ {print $NF}' logs_i4/submit_flow_s1.log)
if [ -z "$AN_R" ] || [ -z "$AN_S" ]; then say "ERROR: could not parse analysis job ids; stopping"; exit 1; fi
say "analysis jobs: search $AN_S, retrieval $AN_R"

# 3. LeMat novelty and reference phases (after the earlier 3-set test job 17187588, which writes the same files)
C3=$(sbatch --parsable -A YOUR_SLURM_ACCOUNT -p shared -t 03:00:00 -c 32 --mem=120G -J uma_lemat_cpu4 \
     -d afterok:$AN_R,afterany:17187588 -o logs_i4/uma_lemat_cpu4_%j.out -e logs_i4/uma_lemat_cpu4_%j.err \
     --wrap "$XENV; cd $PWD; export OMP_NUM_THREADS=1; python -u -W ignore latent/uma_lemat.py collect --sets $SETS && python -u -W ignore latent/uma_lemat.py novelty --n-jobs 32 && python -u -W ignore latent/uma_lemat.py control --n-jobs 32 && python -u -W ignore latent/uma_lemat.py refs")
say "collect/novelty/refs: $C3"

# 4. UMA relaxation (chunk outputs are resumable; the smoke-test entries of chunk 0 are reused)
R4=$(sbatch --parsable -p gpu -t 08:00:00 --array=0-15 --export=ALL,NCH=16,LIMIT=0 -J uma_relax -d afterok:$C3 \
     latent/uma_relax.sh)
say "UMA relax array: $R4"

# 5. hull and summaries (afterany: the hull stage reports missing relaxations itself)
H5=$(sbatch --parsable -A YOUR_SLURM_ACCOUNT -p shared -t 01:00:00 -c 4 --mem=32G -J uma_hull -d afterany:$R4,afterok:$AN_S \
     -o logs_i4/uma_hull_%j.out -e logs_i4/uma_hull_%j.err \
     --wrap "$XENV; cd $PWD; python -u -W ignore latent/uma_lemat.py hull; $OENV; cd ../xtaldist-dev/inversion; python -u -W ignore scripts/latent_sampling_summary_20261127.py results/20261127/latent_sampling_summary_660_s1.json gauss660 local660 flow_t0.4 flow_t0.4_s1")
say "hull + summaries: $H5"
say "chain submitted"

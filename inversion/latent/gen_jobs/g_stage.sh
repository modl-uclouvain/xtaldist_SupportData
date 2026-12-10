#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
# Stage runner for latent/g1_generators.py and the Table 5 summary (reports/v6/DESIGN_generators.md).
# Submitted by reports/v6/SUBMIT_generators.sh, which sets partition, resources and STAGE (and GEN, NT for G3b).
#   smoke        build/score/unique/merge of diffcsppp, --limit 100, tag _smoke (debug)
#   build        G1, six generators                      score        G2, array 0-5 (one generator per task)
#   uniquemerge  G2u, unique + merge + decide            ours         G2o, our flow_t0.4 sets, search and retr
#   relaxcheck   G3 (GPU), --n 10 smoke then --n 300     summary      G5, copy to results/raw, Table 5 JSON
#   G3b (conditional, GEN = space-separated generators from decision_trigger.txt)
#   complement   second 5,000 samples                    relax2test   GPU, --limit 20, tag _test
#   relax2       GPU array, one task of NT per index     post10k      build/score/unique/merge of <g>_10k
#   summary10k   Table 5 JSON with the <g>_10k sets
#   site hardening of our decoded sets (2026-12-01, latent/site_harden.py)
#   hsmoke       harden and hscore on the first 20 rows of each set, tag _hsmoke (debug)
#   hsmokegpu    hrelax and hmerge of the _hsmoke pool (debug-gpu)
#   harden       candidates and selections, all four sets  hscore   pool scoring (novelty, validity)
#   hrelax       GPU array, one task of NT per index       hmerge   frames per selector and cfg
#   hsummary     copy hard/<selector>/*.csv to results/raw, back up and rewrite generator_comparison.json
#   solid-solution orderings (2026-12-01, latent/site_solid_solution.py; --variant ss)
#   sssmoke      ss candidates + hscore, 20 rows per set, tag _sssmoke (debug)  sssmokegpu  hrelax + hmerge (debug-gpu)
#   ss           candidates, array 0-3 (one set each)   sscore   pool scoring     ssrelax  GPU array of NT
#   ssmerge      frames per selector (residual, energy) and cfg
#   pure decodes (eval_pipeline_pruned.py --pure_chemistry): recon runs are run_staged.sh jobs (SUBMIT_generators.sh)
#   pureparity   flag off, cell 00, 3 rows of flow_t0.4 search: CIFs must equal the registered decodes (cmp)
#   pureours     novel_mp20 and pooled uniqueness of the pure decodes (ours --decode pure)
#   fsummary     copy pure/ss outputs to results/raw, rewrite generator_comparison.json with --pure --ss
# Runs the run copy (xtaldist_inv/latent) and stops if it differs from the repository copy.
set -euo pipefail
DEV=/path/to/xtaldist_workspace/xtaldist_development
REPO=$DEV/xtaldist-dev
RUN=$DEV/xtaldist_inv
source /path/to/user_home/miniconda3/etc/profile.d/conda.sh; conda activate orb_env
cd $RUN
export PYTHONPATH=$REPO/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu
export PATH=$PATH:/path/to/user_home/miniconda3/bin  # enumlib enum.x, makestr.x (solid solutions)
GEN=${GEN:-}; GEN=${GEN//:/ }  # SUBMIT passes several generators separated by ":"
echo "stage $STAGE gen $GEN job ${SLURM_JOB_ID:-} task ${SLURM_ARRAY_TASK_ID:-} host $(hostname) $(date)"
sha256sum $REPO/inversion/latent/g1_generators.py latent/g1_generators.py \
  $REPO/inversion/latent/gen_jobs/g_stage.sh latent/gen_jobs/g_stage.sh \
  $REPO/inversion/scripts/generator_comparison_summary_20261201.py \
  $REPO/inversion/latent/site_harden.py latent/site_harden.py \
  $REPO/inversion/latent/site_solid_solution.py latent/site_solid_solution.py \
  $REPO/inversion/eval_pipeline_pruned.py eval_pipeline_pruned.py $REPO/inversion/reconstruct_optimize.py reconstruct_optimize.py
for f in latent/g1_generators.py latent/gen_jobs/g_stage.sh latent/site_harden.py latent/site_solid_solution.py \
         eval_pipeline_pruned.py reconstruct_optimize.py; do
  cmp $REPO/inversion/$f $f || { echo "run copy of $f differs from the repository copy"; exit 1; }
done
for f in g1_generators.py; do
  cmp $REPO/inversion/latent/$f latent/$f || { echo "run copy of $f differs from the repository copy"; exit 1; }
done
python -c "import pymatgen.core, pandas, joblib, mace, torch; print('env ok', pymatgen.core.__version__, torch.__version__)"
if [[ $STAGE == sssmoke || $STAGE == ss ]]; then
  command -v enum.x && command -v makestr.x || { echo "enumlib not on PATH"; exit 1; }
fi
if [[ $STAGE == relaxcheck || $STAGE == relax2test || $STAGE == relax2 || $STAGE == hrelax || $STAGE == hsmokegpu \
      || $STAGE == ssrelax || $STAGE == sssmokegpu ]]; then
  python -c "import torch; assert torch.cuda.is_available(), 'no GPU'; print(torch.cuda.get_device_name(0))"
fi
GENS=(mattergen diffcsp diffcsppp cdvae adit chemeleon)
P="python -u -W ignore latent/g1_generators.py"
RAW=$REPO/inversion/results/raw/latent/l3/gen
copy_raw() {  # CSV/JSON outputs of the run directory into the repository (no pickles)
  mkdir -p $RAW/ours
  for g in "$@"; do mkdir -p $RAW/$g; cp latent/l3/gen/$g/{g1_analysis.csv,counts.json} $RAW/$g/; done
  cp latent/l3/gen/ours/flow_t0.4_{search,retr}.csv latent/l3/gen/ours/flow_t0.4_s1_{search,retr}.csv $RAW/ours/
  cp latent/l3/gen/{relaxcheck.csv,relaxcheck.json,relaxcheck_n10.json,decision.json,decision_trigger.txt} $RAW/
}
case $STAGE in
  smoke)       for st in build score unique merge; do $P $st --gen diffcsppp --limit 100 --tag _smoke; done ;;
  build)       for g in "${GENS[@]}"; do $P build --gen $g; done ;;
  score)       $P score --gen ${GENS[$SLURM_ARRAY_TASK_ID]} ;;
  uniquemerge) for g in "${GENS[@]}"; do $P unique --gen $g; $P merge --gen $g; done; $P decide ;;
  ours)        $P ours --cfg search; $P ours --cfg retr ;;
  relaxcheck)  $P relaxcheck --n 10; $P relaxcheck --n 300 ;;
  summary)     copy_raw "${GENS[@]}"
               cd $REPO; python -W ignore inversion/scripts/generator_comparison_summary_20261201.py \
                 inversion/results/20261201/generator_comparison.json ;;
  complement)  for g in $GEN; do $P complement --gen $g; done ;;
  relax2test)  for g in $GEN; do $P complement --gen $g --tag _test; $P relax2 --gen $g --tag _test --limit 20; done ;;
  relax2)      for g in $GEN; do $P relax2 --gen $g --task $SLURM_ARRAY_TASK_ID --ntasks $NT; done ;;
  post10k)     for g in $GEN; do for st in build score unique merge; do $P $st --gen ${g}_10k; done; done ;;
  extprep)     for g in $GEN; do $P extprep --gen $g; done ;;  # external sets: draw 5,000, keep 2 <= N <= 12
  postext)     for g in $GEN; do for st in build score unique merge; do $P $st --gen $g; done; done ;;  # external sets (EXT)
  summary10k)  copy_raw "${GENS[@]}" $(for g in $GEN; do echo ${g}_10k; done)
               cd $REPO; python -W ignore inversion/scripts/generator_comparison_summary_20261201.py \
                 inversion/results/20261201/generator_comparison_10k.json --ten-k $GEN ;;
  hsmoke)      $P harden --limit 20 --tag _hsmoke; $P hscore --tag _hsmoke ;;
  hsmokegpu)   $P hrelax --tag _hsmoke; for c in search retr; do $P hmerge --cfg $c --limit 20 --tag _hsmoke; done ;;
  harden)      $P harden ;;
  hscore)      $P hscore ;;
  hrelax)      $P hrelax --task $SLURM_ARRAY_TASK_ID --ntasks $NT ;;
  hmerge)      $P hmerge --cfg search; $P hmerge --cfg retr ;;
  hsummary)    for sel in residual occupancy; do mkdir -p $RAW/hard/$sel; cp latent/l3/gen/hard/$sel/*.csv $RAW/hard/$sel/; done
               cd $REPO; OUT=inversion/results/20261201/generator_comparison.json
               [[ -e ${OUT%.json}_before_hardening.json ]] || cp -p $OUT ${OUT%.json}_before_hardening.json
               python -W ignore inversion/scripts/generator_comparison_summary_20261201.py $OUT
               python inversion/scripts/json_additions_check.py ${OUT%.json}_before_hardening.json $OUT ;;
  sssmoke)     $P harden --variant ss --limit 20 --tag _sssmoke; $P hscore --variant ss --tag _sssmoke ;;
  sssmokegpu)  $P hrelax --variant ss --tag _sssmoke
               for c in search retr; do $P hmerge --variant ss --cfg $c --limit 20 --tag _sssmoke; done ;;
  ss)          $P harden --variant ss --task $SLURM_ARRAY_TASK_ID --ntasks 4 ;;
  sscore)      $P hscore --variant ss ;;
  ssrelax)     $P hrelax --variant ss --task $SLURM_ARRAY_TASK_ID --ntasks $NT ;;
  ssmerge)     $P hmerge --variant ss --cfg search; $P hmerge --variant ss --cfg retr ;;
  pureparity)  T=latent/results_flow_t0.4_pureparity_search
               CACHE=latent/l3/flow_t0.4/l3_cache.h5 PARQUET=latent/l3/flow_t0.4/l3_gt.parquet \
                 IDX=latent/l3/flow_t0.4/cells_final/c STATE=latent/state_flow_t0.4_final CELLS=00 STAGE=recon \
                 RETR=0 OUT=$T LIMIT=3 SLURM_ARRAY_TASK_ID=0 DECODER_FLAGS="--lattice_fixes --cell_check_either" \
                 bash latent/run_staged.sh
               n=0; for f in $T/00/cifs/*.cif; do cmp $f latent/results_flow_t0.4_final_search/00/cifs/$(basename $f); n=$((n+1)); done
               [[ $n -ge 3 ]] || { echo "parity: only $n CIFs"; exit 1; }; echo "parity ok: $n CIFs identical" ;;
  pureours)    $P ours --decode pure --cfg search; $P ours --decode pure --cfg retr ;;
  fsummary)    for v in ss/residual ss/energy; do mkdir -p $RAW/$v; cp latent/l3/gen/$v/*.csv latent/l3/gen/$v/*.json $RAW/$v/; done
               cp latent/l3/gen/ours/flow_t0.4_pure_{search,retr}.csv latent/l3/gen/ours/flow_t0.4_s1_pure_{search,retr}.csv $RAW/ours/
               for s in flow_t0.4 flow_t0.4_s1; do cp latent/l3/$s/l3_analysis_pure_{search,retr}.csv \
                 latent/l3/$s/l3_summary_pure_{search,retr}.json $REPO/inversion/results/raw/latent/l3/$s/; done
               cd $REPO; OUT=inversion/results/20261201/generator_comparison.json
               cp -p $OUT ${OUT%.json}_before_pure_ss.json
               python -W ignore inversion/scripts/generator_comparison_summary_20261201.py $OUT --pure --ss
               python inversion/scripts/json_additions_check.py ${OUT%.json}_before_pure_ss.json $OUT
               python inversion/scripts/json_additions_check.py ${OUT%.json}_before_hardening.json $OUT ;;
  *) echo "unknown STAGE $STAGE"; exit 1 ;;
esac
echo "stage $STAGE done $(date)"

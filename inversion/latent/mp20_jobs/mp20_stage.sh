#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
# v6 MP-20 stream (reports/v6/STATUS_mp20.md): flow generator and tripartite decoder retrained on MP-20 train.
# Submitted by reports/v6/SUBMIT_mp20.sh, which sets partition, resources, STAGE and D (decoder A or B).
#   cache      R_ext k = 50 caches of MP-20 train/val/test (rebuild_cache_robust.py: rebuild_cache.py featuriser, one child process per structure)
#   prep       Wyckoff labels of MP-20 train (extract_dataset.py) -> retrieval index; ranker negative caches
#   train_dec  GPU. 1-epoch smoke of n_sg, transport, ranker on the full MP-20 splits, then the full trainings
#   flow       GPU. r_flow.py smoke (1000 steps), full training, sampling T = 0.4 seeds 0 and 1, cell lists
#   nsg|rank   GPU, decoder D, both sample sets        lattice  CPU pool (shared), decoder D, both sets
#   recon      CPU pool (batch node), decoder D, both sets, search and retrieval configurations
#   analyse    GPU, l3_analyse.py --mace for decoder D, both sets, both configurations
#   post       CPU. mp20_score.py novelty + rext for A/B x search/retr, copy to results/raw, Table 5 JSON additions
# Decoder A = MP-20-trained n_sg / ranker / transport, retrieval index from MP-20 train; B = the Alex-MP-20 decoder.
# Runs the run copies (xtaldist_inv) and stops if any differs from the repository copy. Everything resumable.
set -euo pipefail
DEV=/path/to/xtaldist_workspace/xtaldist_development
REPO=$DEV/xtaldist-dev
RUN=$DEV/xtaldist_inv
source /path/to/user_home/miniconda3/etc/profile.d/conda.sh; conda activate orb_env
cd $RUN
export PYTHONPATH=$REPO/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 TQDM_DISABLE=1
NCPU=${SLURM_CPUS_PER_TASK:-4}
echo "stage $STAGE D ${D:-} job ${SLURM_JOB_ID:-} host $(hostname) $(date)"
FILES="scripts/mp20_to_parquet.py scripts/rebuild_cache.py scripts/rebuild_cache_robust.py coord_diffusion/extract_dataset.py coord_diffusion/retrieval.py
       latent/flow/r_flow.py latent/run_staged.sh latent/l3_analyse.py latent/mp20_score.py latent/mp20_jobs/mp20_stage.sh
       n_sg/train_n_sg.py transport/train_transport.py wyckoff/train_wyckoff_ranker.py"
for f in $FILES; do
  cmp $REPO/inversion/$f $f || { echo "run copy of $f differs from the repository copy"; exit 1; }
done
sha256sum $FILES
python -c "import pymatgen.core, pandas, h5py, joblib, torch, mace; print('env ok', pymatgen.core.__version__, torch.__version__)"
if [[ $STAGE == train_dec || $STAGE == flow || $STAGE == nsg || $STAGE == rank || $STAGE == analyse ]]; then
  python -c "import torch; assert torch.cuda.is_available(), 'no GPU'; print(torch.cuda.get_device_name(0))"
fi

S=_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5
MC=cache/mp20_   # cache/mp20_{train,val,test}$S
CK_NSG=n_sg/checkpoints_n_sg_k50_mp20
CK_WYC=wyckoff/checkpoints_wyckoff_ranker_k50_kcurr_mp20
CK_TR=transport/checkpoints_transport_k50_mp20
CK_FLOW=latent/flow/ckpt_mp20
RIDX=common/cache/retrieval_index_k50_mp20.pkl
SETS=${MP20_SETS:-"flow_mp20_t0.4 flow_mp20_t0.4_s1"}  # other sets with the same layout (rounded variant): MP20_SETS, KEY_SUFFIX
SETS=${SETS//:/ }  # SUBMIT passes MP20_SETS separated by ":"
LOGD=$RUN/logs_v6/mp20; mkdir -p $LOGD
CACHES="--train_cache ${MC}train$S --val_cache ${MC}val$S --test_cache ${MC}test$S"
FLOWDATA="--train-cache ${MC}train$S --val-cache ${MC}val$S --test-cache ${MC}test$S
          --train-parquet data/mp20/mp20_train.parquet --ckpt-dir $CK_FLOW"
DECODER_EXTRA=${DECODER_EXTRA:-}; export DECODER_FLAGS="--lattice_fixes --cell_check_either ${DECODER_EXTRA//:/ }"  # DECODER_EXTRA + DEC_SUFFIX: decoder variant (e.g. --pure_chemistry)
export DEC_SUFFIX=${DEC_SUFFIX:-}
if [[ ${D:-} == A ]]; then
  export NSG_CKPT=$CK_NSG/best_model.pt WYC_CKPT=$CK_WYC/best_model.pt TR_CKPT=$CK_TR/best_model.pt RETR_INDEX=$RIDX
elif [[ ${D:-} == B ]]; then
  unset NSG_CKPT WYC_CKPT TR_CKPT RETR_INDEX  # run_staged.sh defaults = the Alex-MP-20 decoder and index
fi

caches_complete() {
  python - <<PY
import h5py, numpy as np, sys
for s in ("train", "val", "test"):
    with h5py.File("${MC}" + s + "$S", "r") as f:
        c = f["cached"][:]
        bad = ~np.isfinite(f["lattice_params"][:]).all(1)
        print(s, "rows", len(c), "cached", int(c.sum()), "lattice not recovered", int(bad.sum()), "r_dim", f["r_vector"].shape[1])
        if not c.all() or f["r_vector"].shape[1] != 187:
            sys.exit(f"{s} cache incomplete or wrong width")
PY
}

setvars() {  # $1 sample set
  export CACHE=latent/l3/$1/l3_cache.h5 PARQUET=latent/l3/$1/l3_gt.parquet IDX=latent/l3/$1/cells_final/c
  export STATE=latent/state_$1_final_$D
}

pool_item() {  # "set cell cfg" -> one cell of a CPU stage (run_staged.sh with a one-cell list)
  local s=$1 c=$2 cfg=$3
  setvars $s
  local log=$LOGD/${D}_${STAGE}_${s}_${cfg}_c$c.log
  if [[ $STAGE == recon ]]; then
    local rf=0; [[ $cfg == retr ]] && rf=1
    CELLS=$c SLURM_ARRAY_TASK_ID=0 SLURM_CPUS_PER_TASK=4 RETR=$rf OUT=latent/results_${s}_final_${D}${DEC_SUFFIX}_$cfg \
      bash latent/run_staged.sh > $log 2>&1 || { echo "FAILED $s $c $cfg (log $log)"; return 1; }
  else
    CELLS=$c SLURM_ARRAY_TASK_ID=0 SLURM_CPUS_PER_TASK=4 bash latent/run_staged.sh > $log 2>&1 \
      || { echo "FAILED $s $c (log $log)"; return 1; }
  fi
  echo "done $s $c $cfg $(date +%T)"
}
export -f pool_item setvars
export LOGD STAGE D

pool() {  # $1 parallel processes, $2 configurations
  local items=()
  for cfg in $2; do for s in $SETS; do
    for f in latent/l3/$s/cells_final/c*.npy; do c=$(basename $f .npy); items+=("$s ${c#c} $cfg"); done
  done; done
  echo "${#items[@]} cells, $1 in parallel"
  printf '%s\n' "${items[@]}" | xargs -P $1 -L 1 bash -c 'pool_item "$@"' _
}

cells() {  # $1 set: cells of 10 rows sorted by N, as in submit_latent_final.sh
  python - <<PY
import numpy as np, pandas as pd, pathlib
D = pathlib.Path("latent/l3/$1"); (D / "cells_final").mkdir(exist_ok=True)
r = pd.read_csv(D / "l3_rows.csv").sort_values(["N", "row"])["row"].to_numpy()
assert len(r) == 660
for i in range(0, len(r), 10):
    np.save(D / "cells_final" / f"c{i // 10:02d}.npy", np.sort(r[i:i + 10]))
print("$1", len(r) // 10, "cells")
PY
}

case $STAGE in
  cache)
    python -u scripts/rebuild_cache_robust.py --failures $LOGD/cache_failures.json --k 50 --k_lat 50 --chem_dim 40 --pca_dim 40 --embedding mattervial_pca \
      --embedding_composition mattervial_nmf --parquet_template 'data/mp20/mp20_{split}.parquet' --n-workers $NCPU \
      2>&1 | grep --line-buffered -vE "it/s|s/it|RuntimeWarning|target_vol"
    caches_complete ;;
  prep)
    caches_complete
    python -u coord_diffusion/extract_dataset.py --split train --parquet data/mp20/mp20_train.parquet \
      --cache ${MC}train$S --out coord_diffusion/data/mp20_train --n-jobs $NCPU
    [[ -s $RIDX ]] || python -u coord_diffusion/retrieval.py --train-cache ${MC}train$S \
      --chunks coord_diffusion/data/mp20_train --index $RIDX
    python -u - <<PY
import sys, time
sys.path[:0] = ["wyckoff", "common"]
from train_wyckoff_ranker import _build_or_load_negative_cache
for s in ("train", "val", "test"):  # same arguments as the k = 50 kcurr ranker (config.json), default cache dir
    t = time.time()
    d = _build_or_load_negative_cache("${MC}" + s + "$S", "cache", 20, 50000, 30.0, 256, 42, None)
    print(s, len(d["sample_pair_id"]), "samples", len(d["pair_keys"]), "pairs", f"{time.time() - t:.0f}s", flush=True)
PY
    ;;
  train_dec)
    # MODELS (space or ":" separated, default "nsg tr wyc"). Stopping rule (STATUS_mp20.md decision 4): validation loss
    # without improvement for PATIENCE = 15 epochs (the ranker only after its K curriculum reaches k_max), best-validation
    # checkpoint kept, ReduceLROnPlateau(0.5, patience 5) as in the originals; epoch cap 300 (stop.json records
    # stop_reason epoch_cap if the cap binds). Other settings of the final k = 50 models (their config.json).
    caches_complete
    MODELS=${MODELS:-"nsg tr wyc"}; MODELS=${MODELS//:/ }
    PAT="--early_stop_patience 15 --epochs 300"
    run() { local dir=$1; shift; [[ -f $dir/test_metrics.json ]] && { echo "$dir finished"; return; }
            local r=""; [[ -f $dir/last.pt ]] && r="--resume $dir/last.pt"; python -u "$@" --save_dir $dir $r; }
    for m in $MODELS; do
      case $m in
        nsg) A="n_sg/train_n_sg.py $CACHES --k 50 --k_lat 50 --comp_dim 30 --batch_size 128 --lr 1e-3 --dropout 0.1 --workers 6 --no_wandb"; DIR=$CK_NSG ;;
        tr)  A="transport/train_transport.py $CACHES --batch_size 64 --workers 2 --k 50 --k_lat 50 --comp_dim 30 --no_amp --no_wandb"; DIR=$CK_TR ;;
        wyc) A="wyckoff/train_wyckoff_ranker.py $CACHES --batch_size 32 --workers 4 --k 50 --k_lat 50 --comp_dim 30 --no_amp --no_wandb"; DIR=$CK_WYC ;;
        *) echo "unknown model $m"; exit 1 ;;
      esac
      # smoke: one epoch on the full MP-20 splits (separate save dir), then the full training
      [[ -f ${DIR}_smoke/test_metrics.json ]] || python -u $A --epochs 1 --save_dir ${DIR}_smoke
      run $DIR $A $PAT
      echo "$DIR"; cat $DIR/stop.json $DIR/test_metrics.json; echo
    done ;;
  flow)
    caches_complete
    OV=/path/to/xtaldist_workspace/conda_envs/cudnn98_overlay/nvidia/cudnn/lib
    export LD_LIBRARY_PATH=$OV:${LD_LIBRARY_PATH:-} LD_PRELOAD=$OV/libcudnn.so.9 PYTHONPATH=$PYTHONPATH:common
    if [[ ! -f $CK_FLOW/train_log.csv || $(tail -1 $CK_FLOW/train_log.csv | cut -d, -f1) != 150000 ]]; then
      python -u latent/flow/r_flow.py train --steps 1000 --eval-every 250 --test $FLOWDATA
      python -u latent/flow/r_flow.py train --steps 150000 --eval-every 1000 $FLOWDATA
    fi
    T=${FLOW_TEMP:-0.4}  # 0.6 from latent/flow/mp20_tune/temp_selection_base.json (2026-12-03); sets flow_mp20_t$T[_s1]
    for seed in 0 1; do
      o=flow_mp20_t$T; [[ $seed == 1 ]] && o=flow_mp20_t${T}_s1
      [[ -s latent/l3/$o/l3_rows.csv ]] && { echo "$o exists"; continue; }
      python -u latent/flow/r_flow.py sample --ckpt best.pt --temp $T --seed $seed --out-name $o --n-jobs $NCPU $FLOWDATA
    done
    for s in $SETS; do cells $s; done ;;
  nsg|rank)
    for s in $SETS; do
      [[ -d latent/l3/$s/cells_final ]] || cells $s
      setvars $s
      export CELLS=$(for f in latent/l3/$s/cells_final/c*.npy; do c=$(basename $f .npy); printf "%s " ${c#c}; done)
      echo "== $STAGE $D $s"; bash latent/run_staged.sh
    done ;;
  lattice) pool $((NCPU / 4)) none ;;
  recon)   pool $((NCPU / 4)) "search retr" ;;
  analyse)
    for cfg in search retr; do for s in $SETS; do
      python -u -W ignore latent/l3_analyse.py --sampler $s --results latent/results_${s}_final_${D}${DEC_SUFFIX}_$cfg --mace \
        --device cuda --tag _final_${D}${DEC_SUFFIX}_$cfg --nominal-parquet data/mp20/mp20_train.parquet | tail -30
    done; done ;;
  post)
    for v in A_search A_retr B_search B_retr; do
      python -u -W ignore latent/mp20_score.py novelty --var $v --sets $SETS --dec-suffix "$DEC_SUFFIX"
      python -u -W ignore latent/mp20_score.py rext --var $v --sets $SETS --dec-suffix "$DEC_SUFFIX"
    done
    RAW=$REPO/inversion/results/raw/latent/l3
    for s in $SETS; do
      mkdir -p $RAW/$s
      cp latent/l3/$s/{l3_rows.csv,flow_diagnostics.json} latent/l3/$s/l3_analysis_final_[AB]*_*.csv \
         latent/l3/$s/l3_summary_final_[AB]*_*.json $RAW/$s/
    done
    mkdir -p $RAW/gen_mp20; cp -r latent/l3/gen_mp20/ours latent/l3/gen_mp20/pull $RAW/gen_mp20/
    mkdir -p $REPO/inversion/results/raw/latent/flow_mp20
    cp $CK_FLOW/train_log.csv $REPO/inversion/results/raw/latent/flow_mp20/
    for d in $CK_NSG $CK_TR $CK_WYC; do
      mkdir -p $REPO/inversion/results/raw/decoder_mp20/$(basename $d)
      cp $d/{config.json,test_metrics.json,training_history.json} $REPO/inversion/results/raw/decoder_mp20/$(basename $d)/
    done
    python -u -W ignore latent/mp20_score.py summary $REPO/inversion/results/20261201/generator_comparison.json \
      --sets $SETS --key-suffix "${KEY_SUFFIX:-}" --dec-suffix "$DEC_SUFFIX" ;;
  *) echo "unknown STAGE $STAGE"; exit 1 ;;
esac
echo "stage $STAGE done $(date)"

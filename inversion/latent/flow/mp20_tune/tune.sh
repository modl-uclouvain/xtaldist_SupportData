#!/bin/bash
# MP-20 flow tuning (v6, 2026-12-03). All choices are made before decoding.
# Step 1 (no training): temperature of the existing checkpoint (latent/flow/ckpt_mp20, 1024x6, best validation at
#          step 11000) in 1.0, 0.8, 0.6, 0.4 by the rule of the Alex-MP-20 flow: median distance to the nearest training
#          vector, as a ratio to the same distance of real crystals, closest to 1; reference crystals are the MP-20
#          validation split (test split untouched). MODE=temps, CKDIR and TAG select the checkpoint.
# Step 2 (only if decided after step 1): architecture and dropout on MP-20 validation loss (EMA network, fixed
#          evaluation noise), early stop after PATIENCE evaluations without improvement, cap 150000 steps (OneCycle
#          over 150000 as the original). Grid (width, blocks) 256x3, 512x3, 512x6, 1024x6 x dropout 0, 0.1, 0.2;
#          1024x6 without dropout is the existing run. Then step 1 again on the selected checkpoint.
# Usage (from xtaldist_inv, on a GPU node): MODE=smoke|sweep|temps bash latent/flow/mp20_tune/tune.sh
#        select steps run on CPU: python latent/flow/mp20_tune/choose.py arch|temp
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
OV=/path/to/xtaldist_workspace/conda_envs/cudnn98_overlay/nvidia/cudnn/lib
export LD_LIBRARY_PATH=$OV:${LD_LIBRARY_PATH:-} LD_PRELOAD=$OV/libcudnn.so.9
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:common:${PYTHONPATH:-}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python
S=_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5
DATA="--train-cache cache/mp20_train$S --val-cache cache/mp20_val$S --test-cache cache/mp20_test$S --train-parquet data/mp20/mp20_train.parquet"
T=latent/flow/mp20_tune
CK=latent/flow/ckpt_mp20_tune
PATIENCE=15
$PY -c "import torch; assert torch.cuda.is_available(); print('gpus', torch.cuda.device_count())"
sha256sum latent/flow/r_flow.py $T/tune.sh

case $MODE in
smoke)  # full data, few steps (identity of defaults, new options, sampling with a non-default architecture)
  rm -rf $T/smoke; mkdir -p $T/smoke
  $PY -u $T/r_flow_20261202.py train --steps 300 --eval-every 100 $DATA --ckpt-dir $T/smoke/old > $T/smoke/old.log
  $PY -u latent/flow/r_flow.py train --steps 300 --eval-every 100 $DATA --ckpt-dir $T/smoke/new > $T/smoke/new.log
  $PY - <<PY
import csv
f = lambda p: [(r["step"], r["train_loss"], r["val_loss_ema"]) for r in csv.DictReader(open(p))]
a, b = f("$T/smoke/old/train_log.csv"), f("$T/smoke/new/train_log.csv")
print("old", a); print("new", b)
assert a == b, "defaults do not reproduce the original training"
print("IDENTICAL defaults: PASSED")
PY
  $PY -u latent/flow/r_flow.py train --steps 600 --eval-every 100 --width 256 --blocks 3 --dropout 0.1 --patience 2 \
    $DATA --ckpt-dir $T/smoke/w256 | tail -4
  cat $T/smoke/w256/done.json; echo
  $PY -u latent/flow/r_flow.py sample --ckpt best.pt --temp 0.6 --per-n 5 --seed 0 --n-jobs 8 $DATA \
    --test-cache cache/mp20_val$S --ckpt-dir $T/smoke/w256 --out-name flow_mp20tune_smoke | tail -5 ;;
sweep)  # 11 configurations, 3 per GPU; a configuration with done.json is skipped (resumable per configuration)
  NG=$($PY -c "import torch; print(torch.cuda.device_count())")
  i=0
  for wb in 256x3 512x3 512x6 1024x6; do
    for d in 0 0.1 0.2; do
      [[ $wb == 1024x6 && $d == 0 ]] && continue
      w=${wb%x*}; b=${wb#*x}; dir=$CK/w${w}_b${b}_d$d
      if [[ -f $dir/done.json ]]; then echo "$dir done"; continue; fi
      mkdir -p $dir
      CUDA_VISIBLE_DEVICES=$((i % NG)) $PY -u latent/flow/r_flow.py train --steps 150000 --eval-every 1000 \
        --width $w --blocks $b --dropout $d --patience $PATIENCE $DATA --ckpt-dir $dir > $dir/train.log 2>&1 &
      i=$((i + 1))
    done
  done
  wait
  ls $CK/*/done.json | wc -l ;;
temps)  # CKDIR (default the existing MP-20 checkpoint) at four temperatures, seed 0, validation split as reference
  CKDIR=${CKDIR:-latent/flow/ckpt_mp20}; TAG=${TAG:-base}
  for t in 1.0 0.8 0.6 0.4; do
    o=flow_mp20tune_${TAG}_t$t
    [[ -s latent/l3/$o/flow_diagnostics.json ]] && { echo "$o exists"; continue; }
    $PY -u latent/flow/r_flow.py sample --ckpt best.pt --temp $t --seed 0 --n-jobs 8 $DATA \
      --test-cache cache/mp20_val$S --ckpt-dir $CKDIR --out-name $o | grep -E "d_nn_ratio_median|no_cell|ckpt_step"
  done ;;
*) echo "MODE smoke | sweep | temps"; exit 1 ;;
esac
echo "mode $MODE done $(date)"

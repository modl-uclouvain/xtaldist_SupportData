#!/bin/bash
# Property locality (JARVIS-DFT, locked 10k subset, kNN nMAE) with the learned element spaces of Rignanese (v6 SI,
# 2026-12-03). Runs collaborator/jarvis_evaluation/run_e6_sweep_10k.py --sources (registered code path otherwise):
# learned spaces gm_net4 gm_net8 and equal-dimension controls global_pca4 global_pca8 (MatterVial PCA) and
# icsd_pca4 icsd_pca8 (ICSD substitution PCA); compared with the registered sweep directly (no anchor rerun: 34 of the
# 10,000 locked structures contain He, Ar or Ne, which the learned spaces lack; they are excluded here and listed in
# excluded_structures.json). Early fusion only (construction of R), norm linf, w_chem 0 0.1 0.25 0.5 0.75 1, plus
# composition only (author decision 2026-12-03). Bootstrap 200 resamples (as stated in the SI; script default 1000), m-out-of-n 0.3, k = 5 and 10.
# Usage: sbatch [resources] --export=ALL,MODE=smoke|full benchmarks/element_spaces/run_es_locality.sh
set -euo pipefail
REPO=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev
CJ=$REPO/collaborator/jarvis_evaluation
DATA=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_experiments/jarvis_evaluation/data
source "$(conda info --base)/etc/profile.d/conda.sh"  # as run_jarvis_eval_10k.sh (ML39 needs its own libstdc++)
set +u; conda activate ML39; set -u
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}
PY=$CONDA_PREFIX/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$CJ:$REPO/benchmarks/jarvis:$REPO/src:$REPO/benchmarks/elemental_embeddings_benchmarking:${PYTHONPATH:-}"  # wrapper path + utils.embedding_utils
cd $CJ
sha256sum run_e6_sweep_10k.py $REPO/benchmarks/element_spaces/run_es_locality.sh
$PY -c "import sys; sys.path.insert(0, '$REPO/src'); from xtaldist.embeddings import load_gm_element_space as f; print('env ok', len(f('net', 8)))"
COMMON="--jarvis-structures $DATA/jarvis_dft_3d_with_structures.csv --jarvis-features $DATA/jarvis_dft_3d_mattervial_features.csv
        --static-embeddings-dir $REPO/benchmarks/elemental_embeddings_benchmarking/elemental_embeddings
        --norms linf --char-lengths none --k-nn 5 10 --n-boot 200 --n-jobs ${SLURM_CPUS_PER_TASK:-8}
        --fusion-modes early_fusion composition_only_sources"
case $MODE in
smoke)  # first 300 locked jids (sorted), two sources, two w_chem values, 20 bootstrap resamples
  OUT=$REPO/benchmarks/element_spaces/results/debug/locality_smoke_${SLURM_JOB_ID:-login}
  mkdir -p $OUT
  $PY -c "import json; j = sorted(json.load(open('$CJ/data/locked_subset_jids.json'))['jids'])[:300]; json.dump({'jids': j}, open('$OUT/locked_subset_jids.json', 'w'))"
  $PY -u run_e6_sweep_10k.py $COMMON --sources gm_net4 global_pca4 --w-chem-values 0.1 1.0 --n-boot 20 \
    --subsample-dir $OUT --output-dir $OUT
  $PY - <<PY
import json, pandas as pd
d = pd.read_csv("$OUT/summary_metrics_10k.csv")
print(d.groupby("metric").size().to_string())
print(json.load(open("$OUT/excluded_structures.json"))["n_excluded"], "excluded")
assert d["metric"].nunique() == 2 * (2 + 1), "expected 6 configurations"
print("SMOKE PASSED")
PY
  ;;
full)  # one source per job (SOURCE), own folder, so parallel jobs never write the same summary file;
        # a timed-out job resumes per configuration and property when resubmitted
  : "${SOURCE:?set SOURCE to one of gm_net4 gm_net8 global_pca4 global_pca8 icsd_pca4 icsd_pca8}"
  OUT=$CJ/results/sweep_G_gm_element_spaces/$SOURCE
  mkdir -p $OUT
  ln -sf ../../../data/locked_subset_jids.json $OUT/locked_subset_jids.json
  # all seven sources fix the common element set (and so the excluded structures), even though one is run
  $PY -u run_e6_sweep_10k.py $COMMON --sources $SOURCE --common-with gm_net4 gm_net8 global_pca4 global_pca8 icsd_pca4 icsd_pca8 \
    --subsample-dir $OUT --output-dir $OUT ;;
*) echo "MODE smoke | full"; exit 1 ;;
esac
echo "locality $MODE done $(date)"

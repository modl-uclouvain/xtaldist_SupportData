#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
# Analysis of the flow lattice-recovery rerun on the overlay latfix_20261207/flow_inv (build_flow_overlay.py),
# changed rows only (2026-12-09). STAGE:
#   rows      overlay l3/<s>/l3_rows.csv = original with lat_residual from flow/lat_residual/<s>.csv (lat_residual_all.py)
#   validate  GPU: l3_analyse_reuse.py on the ORIGINAL decodes of flow_t0.4 search with the 10 rerun control rows as
#             "changed"; must reproduce the original analysis (all columns except lat_residual)
#   analyse   GPU array 0-15: l3_analyse_reuse.py per (set, decode variant), --mace
#   ours      CPU: g1_generators.py ours (final, pure) x (search, retr)
#   mp20      CPU: mp20_score.py novelty A_search, A_retr (raw and _pure), sets flow_mp20_t0.6 (+_s1)
#   hprep     CPU: seed_hard.py prep, VARIANT=hard|ss     hrelax  GPU: seed_hard.py relax     hmerge  CPU: g1 hmerge
set -euo pipefail
OV=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/latfix_20261207/flow_inv
ORIG=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
LF=$ORIG/latfix_20261207/flow
cd $OV
source /path/to/user_home/miniconda3/etc/profile.d/conda.sh; conda activate orb_env
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cpu
export PATH=$PATH:/path/to/user_home/miniconda3/bin  # as gen_jobs/g_stage.sh; the solid-solution
# orderings use the deterministic rounding + farthest-point method of site_solid_solution.py (no enumlib since 2026-12-02)
NJ=${SLURM_CPUS_PER_TASK:-4}
echo "stage $STAGE task ${SLURM_ARRAY_TASK_ID:-} host $(hostname) $(date)"
gpu () { python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "no CUDA"; exit 1; }; }
JOBS=()
for s in flow_t0.4 flow_t0.4_s1; do for d in final pure; do for c in search retr; do JOBS+=("$s ${d}_$c alex"); done; done; done
for s in flow_mp20_t0.6 flow_mp20_t0.6_s1; do for d in final_A final_A_pure; do for c in search retr; do JOBS+=("$s ${d}_$c mp20"); done; done; done
case $STAGE in
  rows)
    python - <<PY
import pandas as pd
for s in ("flow_t0.4", "flow_t0.4_s1", "flow_mp20_t0.6", "flow_mp20_t0.6_s1"):
    m = pd.read_csv("$ORIG/latent/l3/%s/l3_rows.csv" % s)
    n = pd.read_csv("$LF/lat_residual/%s.csv" % s).set_index("row")
    assert len(n) == len(m)
    m["lat_residual_previous"] = m["lat_residual"]
    m["lat_residual"] = n.loc[m["row"], "lat_residual"].to_numpy()
    m.to_csv("latent/l3/%s/l3_rows.csv" % s, index=False)
    print(s, "lat_residual median", round(m["lat_residual_previous"].median(), 4), "->", round(m["lat_residual"].median(), 4))
PY
    ;;
  validate)
    gpu
    python - <<PY
import json
d = json.load(open("$LF/flow_t0.4/rows/rerun_rows.json"))
json.dump({"changed": d["control"]}, open("$OV/validate_rows.json", "w"))
PY
    python -u -W ignore latent/l3_analyse_reuse.py --sampler flow_t0.4 --results $ORIG/latent/results_flow_t0.4_final_search \
      --reuse $ORIG/latent/l3/flow_t0.4/l3_analysis_final_search.csv --changed $OV/validate_rows.json --tag _validate --mace --device cuda
    python - <<PY
import pandas as pd, numpy as np
a = pd.read_csv("$ORIG/latent/l3/flow_t0.4/l3_analysis_final_search.csv").set_index("row")
b = pd.read_csv("latent/l3/flow_t0.4/l3_analysis_validate.csv").set_index("row")
bad = []
for c in a.columns:
    if c == "lat_residual" or c not in b.columns:
        continue
    x, y = a[c], b.loc[a.index, c]
    if x.dtype.kind in "fc" or y.dtype.kind in "fc":
        eq = np.isclose(pd.to_numeric(x, errors="coerce"), pd.to_numeric(y, errors="coerce"), rtol=1e-6, atol=1e-6, equal_nan=True)
    else:
        eq = (x.astype(str) == y.astype(str)).to_numpy()
    if not eq.all():
        bad.append((c, int((~eq).sum()), list(a.index[~eq][:5])))
print("VALIDATION differences:", bad if bad else "none")
PY
    ;;
  analyse)
    gpu
    read s v kind <<< "${JOBS[$SLURM_ARRAY_TASK_ID]}"
    EXTRA=""; [[ $kind == mp20 ]] && EXTRA="--nominal-parquet data/mp20/mp20_train.parquet"
    python -u -W ignore latent/l3_analyse_reuse.py --sampler $s --results latent/results_${s}_$v \
      --reuse $ORIG/latent/l3/$s/l3_analysis_$v.csv --changed $LF/$s/rows/rerun_rows.json --tag _$v --mace --device cuda $EXTRA ;;
  ours)
    for d in final pure; do for c in search retr; do python -u -W ignore latent/g1_generators.py ours --decode $d --cfg $c --n-jobs $NJ; done; done ;;
  mp20)
    for suf in "" _pure; do for v in A_search A_retr; do
      python -u -W ignore latent/mp20_score.py novelty --var $v --sets flow_mp20_t0.6 flow_mp20_t0.6_s1 --dec-suffix "$suf" --n-jobs $NJ
    done; done ;;
  hprep)  python -u -W ignore latent/seed_hard.py prep --variant $VARIANT --n-jobs $NJ ;;
  hrelax) gpu; python -u -W ignore latent/seed_hard.py relax --variant $VARIANT ;;
  hmerge) for c in search retr; do python -u -W ignore latent/g1_generators.py hmerge --variant $VARIANT --cfg $c --n-jobs $NJ; done ;;
  *) echo "unknown STAGE $STAGE"; exit 1 ;;
esac
echo "stage $STAGE done $(date)"

#!/bin/bash
# Run the paper's inversion summaries on one run directory, with the commands recorded in reproducibility/claims.toml.
#   INV=<run dir (xtaldist_inv or an overlay)> OUT=<output dir> bash inversion/scripts/run_inversion_summaries.sh
# Writes final_inversion_summary.json, summary_final_{search,retr}_nodup.json, heldout_summary.json,
# stage2_pipeline_summary.json into OUT. Used for the lattice-recovery rerun (2026-12-08) and its control.
set -euo pipefail
: "${INV:?}" "${OUT:?}"
cd "$(dirname "$0")/../.."
PY=${PY:-/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python}
export XTALDIST_INV=$INV PYTHONPATH=$PWD/src
mkdir -p "$OUT"
for c in search retr; do
  $PY inversion/scripts/recon_summary.py $INV/final_cc/results_eval_$c "$OUT/summary_final_${c}_nodup.json" \
    inversion/results/20261121/test_overlap_flags.npy > "$OUT/recon_$c.log"
done
cd inversion
$PY scripts/final_summary_20261127.py "$OUT/final_inversion_summary.json" > "$OUT/final.log"
$PY scripts/heldout_summary_20261126.py "$OUT/heldout_summary.json" --search final_cc/results_heldout_search \
  --retr final_cc/results_heldout_retr --wide "" --eval "final_cc/results_eval_{cfg}/*" \
  --oracle heldout/oracle/t1_fit_final.jsonl > "$OUT/heldout.log"
$PY scripts/stage2_pipeline_summary_20261201.py --out "$OUT/stage2_pipeline_summary.json" > "$OUT/stage2.log"
echo "done $OUT"

#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=debug
#SBATCH --job-name=es_J2_debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=230G
#SBATCH --time=00:50:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
# J2 (DESIGN_element_spaces.md section 7): smoke test of every element-space stage on the full inputs
# with limits. The full jobs depend on this job (afterok). It also writes the full G8 and RX8 train
# feature files, which J3/J4 then skip. Debug outputs go to results/debug/ with the job id in the name.
set -euo pipefail
source /path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/element_spaces/es_common.sh
D=$RESULTS/debug
T=_debug_${SLURM_JOB_ID:-local}
mkdir -p "$D"
B15G="$ES/b15g_element_spaces.py"
echo "Start $(date) cpus=$NJ tag=$T"

echo "=== 1. unit tests and embedding regression"
use_xtaldist
cd "$REPO" && python -m pytest -q tests/test_gm_element_space.py
use_novelty
python "$ES/embedding_regression.py" snapshot "$D/regression_after$T.npz"
python "$ES/embedding_regression.py" compare "$RESULTS/regression/before.npz" "$D/regression_after$T.npz"

echo "=== 2. b15g featurize: G8 and RX8 train in full, the other nine sets with --limit 100"
OTHER=(test gen_mattergen gen_diffcsp gen_diffcsppp gen_cdvae gen_adit gen_chemeleon train_noise_0.03 relabel)
for F in G8 RX8; do
  python -u "$B15G" featurize --form $F --sets train --n-jobs "$NJ"
  python -u "$B15G" featurize --form $F --sets "${OTHER[@]}" --limit 100 --n-jobs "$NJ"
done

echo "=== 3. b15g analyze --lim 100 and hierarchy (5 families)"
python -u "$B15G" analyze --forms F0 F1 F2 F9 G8 RX8 --lim 100 --n-jobs 24 \
    --out "$D/n15g_formulations$T.json" --parts-dir "$D/n15g_parts$T"
python -u "$B15G" hierarchy --forms F0 F1 F9 G8 RX8 --lim 100 --n-families 5 --n-jobs "$NJ" \
    --out "$D/n15g_hierarchy$T.json" --parts-dir "$D/n15g_hierarchy_parts$T"
python - "$D/n15g_formulations$T.json" "$D/n15g_hierarchy$T.json" <<'EOF'
import json, sys
F, H = (json.load(open(p)) for p in sys.argv[1:3])
for m, blk in F["masks"].items():
    for f, r in blk["forms"].items():
        assert r["relabel"]["n"] > 0 and r["relabel"]["n_noise"] > 0 and r["n_queries"] > 0, (m, f)
        assert r["relabel"]["auc_relabel_vs_noise003"] is not None and r["copy_auc_nn_any"] is not None, (m, f)
    assert "G8-F1" in blk["paired"] and "RX8-F9" in blk["paired"]
assert H["n_triplets_valid_all_forms"] > 0 and H["forms"]["G8"]["all"]["pass_rate"] is not None
print("b15g debug checks passed:", {m: b["n_rows"] for m, b in F["masks"].items()})
EOF

echo "=== 4. e8 G8 (5 families), task 3c (1,000 formulas), RQ1-RQ4, E4 G8 (100 pairs)"
use_xtaldist
cd "$REPO/benchmarks/metric_properties"
python -u e8_hierarchy.py --embedding gm_element_space --gm-route net --gm-dim 8 --splits train \
    --n-families 5 --n-reps 3 --k 50 --n-boot 400 --seed 23 --max-sites 12 --skip-worked-example \
    --n-jobs 32 --figures-dir "$D" --tag "_gm_G8$T"
python -u e4_degeneracy.py --splits train val test --limit 100 --k 100 --k-lat 100 --sm-tol 1e-5 \
    --n-jobs 32 --gauss-embedding gm_element_space --emb-kwargs '{"route": "net", "dim": 8, "centre": false}' \
    --figures-dir "$D" --tag "_gm_G8$T"
E5=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_experiments/E5_completeness/task3_composition_injectivity/results
python -u "$REPO/benchmarks/completeness/task3_composition_injectivity/compression_sweep/run_gm_rows.py" \
    --synthetic-path "$E5/synthetic_formulas.npz" --real-path "$E5/real_compositions.npz" \
    --out "$D/task3c_gm_rows$T.csv" --limit 1000 --n-jobs 32
python -u "$REPO/benchmarks/elemental_embeddings_benchmarking/phase10_gm_element_spaces.py" \
    --out "$D/phase10_gm_rq$T.json" --figures-dir "$D/phase10_figures$T"

echo "=== 5. summary on the debug outputs"
mkdir -p "$D/e8$T" "$D/e4$T"
cp "$D/e8_hierarchy_gm_G8$T.json" "$D/e8$T/e8_hierarchy_gm_G8.json"
cp "$D/e4_degeneracy_gm_G8$T.json" "$D/e4$T/e4_degeneracy_gm_G8.json"
python -u "$ES/summarize_element_spaces.py" --formulations "$D/n15g_formulations$T.json" \
    --hierarchy "$D/n15g_hierarchy$T.json" --e8-dir "$D/e8$T" --e4-dir "$D/e4$T" \
    --task3c "$D/task3c_gm_rows$T.csv" --rq "$D/phase10_gm_rq$T.json" --out "$D/si_element_spaces$T.json"
echo "J2 passed. End $(date)"

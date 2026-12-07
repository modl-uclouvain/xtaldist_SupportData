#!/bin/bash
#SBATCH --partition=debug-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=00:30:00
#SBATCH --job-name=i3_smoke
#SBATCH --output=i3_smoke_%j.out
#SBATCH --error=i3_smoke_%j.err
#SBATCH --account=YOUR_SLURM_ACCOUNT
# Functional test of I3 additions (indices, recovered composition, SM/CIF records, resume, timeout).
set -uo pipefail
PYTHON=/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python
OV=/path/to/xtaldist_workspace/conda_envs/cudnn98_overlay/nvidia/cudnn/lib
export LD_LIBRARY_PATH=$OV:${LD_LIBRARY_PATH:-}; export LD_PRELOAD=$OV/libcudnn.so.9
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
ARGS="--nsg_checkpoint n_sg/checkpoints_n_sg/best_model.pt
  --wyckoff_checkpoint wyckoff/checkpoints_wyckoff_ranker/best_model.pt
  --transport_checkpoint transport/checkpoints_transport/best_model.pt
  --test_cache cache/test_full_mattervial_pca_d40_k200_klat200_compmattervial_cache.h5
  --top_n 5 --top_sg 5 --lattice_threshold 0.05 --wyckoff_base 30 --wyckoff_multiplier 10
  --wyckoff_max 300 --wyckoff_temp 1.0 --top_k_reconstruct 25 --n_show 0 --device cuda"
D=manneback_check/i3_smoke
for pass in 1 2; do
  echo "=== pass $pass $(date +%T)"
  $PYTHON -u eval_pipeline_pruned.py $ARGS --indices manneback_check/i3_smoke_rows.npy \
    --composition_source recovered --save_dir $D 2>&1 | grep -E "Resuming|Samples evaluated|Error|Traceback|line [0-9]+" | head
done
echo "=== timeout pass $(date +%T)"
$PYTHON -u eval_pipeline_pruned.py $ARGS --indices manneback_check/i3_timeout_row.npy --timeout_s 3 \
  --save_dir ${D}_timeout 2>&1 | grep -E "TIMEOUT|Error|Traceback" | head
echo "=== records"; cat $D/records.jsonl | $PYTHON -c "
import sys, json
for l in sys.stdin:
    r = json.loads(l)
    print(r['row'], r['material_id'], 'comp=label:', r['composition_equals_label'], 'best_rank', r['best_rank'],
          'geom %.2e chem %.2e' % (r['best_recon_amd'], r['best_recon_chem']), 'best_match', r['best_match'],
          'n_checked', sum(x['match'] is not None for x in r['recon']), 'wall %.0fs' % r['wall_s'])"
cat ${D}_timeout/records.jsonl; ls $D/cifs

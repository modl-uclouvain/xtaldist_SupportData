#!/bin/bash
#SBATCH --partition=debug-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=15000
#SBATCH --time=00:40:00
#SBATCH --job-name=i2_jaxfix
#SBATCH --output=i2_jaxfix_%j.out
#SBATCH --error=i2_jaxfix_%j.err
#SBATCH --account=YOUR_SLURM_ACCOUNT
# JAX/torch cuDNN conflict fix: torch 2.7.1 pins cuDNN 9.5.1, jax 0.10.2 needs >=9.8.
# cuDNN 9.8.0.87 lives in a separate overlay (orb_env untouched) and is preloaded here.
set -uo pipefail
PYTHON=/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python
OV=/path/to/xtaldist_workspace/conda_envs/cudnn98_overlay/nvidia/cudnn/lib
export LD_LIBRARY_PATH=$OV:${LD_LIBRARY_PATH:-}
export LD_PRELOAD=$OV/libcudnn.so.9
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src:${PYTHONPATH:-}
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
echo "Node $(hostname)  $(date)"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

echo "--- smoke: torch conv (cuDNN) then JAX GPU jit ---"
$PYTHON - <<'PY'
import torch
x = torch.randn(4, 3, 32, 32, device="cuda")
y = torch.nn.Conv2d(3, 8, 3).cuda()(x)
print("torch", torch.__version__, "cudnn", torch.backends.cudnn.version(), "conv ok", tuple(y.shape))
import jax, jax.numpy as jnp
print("jax devices", jax.devices())
f = jax.jit(jax.value_and_grad(lambda a: jnp.sum(jnp.sin(a) ** 2)))
v, g = f(jnp.arange(1000.0))
print("jax jit ok", float(v), jax.default_backend())
import jax_polish; print("jax_polish import ok")
PY
[ $? -eq 0 ] || { echo "SMOKE FAILED"; exit 1; }

CACHE=./cache/test_full_mattervial_pca_d40_k200_klat200_compmattervial_cache.h5
echo "--- eval_pipeline_pruned --limit 5 (compare to Manneback job 8409201) ---"
$PYTHON -u eval_pipeline_pruned.py \
    --nsg_checkpoint ./n_sg/checkpoints_n_sg/best_model.pt \
    --wyckoff_checkpoint ./wyckoff/checkpoints_wyckoff_ranker/best_model.pt \
    --transport_checkpoint ./transport/checkpoints_transport/best_model.pt \
    --test_cache $CACHE \
    --top_n 5 --top_sg 5 --lattice_threshold 0.05 \
    --wyckoff_base 30 --wyckoff_multiplier 10 --wyckoff_max 300 --wyckoff_temp 1.0 \
    --top_k_reconstruct 25 --limit 5 --n_show 5 --device cuda --verbose \
    --save_dir ./manneback_check/pruned_pipeline_jaxfix
echo "=== done $(date) ==="

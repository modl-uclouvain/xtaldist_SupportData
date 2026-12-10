#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/latfix_20261207/logs/%x_%j.out
# Recompute lattice_params of the 950 evaluation rows (recompute_lattice.py). LIMIT_TEST=1 -> 20 rows into a test file.
set -euo pipefail
cd /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv
export PYTHONPATH=/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/path/to/xtaldist_workspace/conda_envs/orb_env/bin/python
$PY -c "import xtaldist.lattice as L, inspect; assert 'volume' in inspect.signature(L.recover_lattice).parameters; print(L.__file__)"
sha256sum ../xtaldist-dev/src/xtaldist/lattice.py latfix_20261207/recompute_lattice.py
$PY -u -W ignore latfix_20261207/recompute_lattice.py latfix_20261207/lattice_params_eval.jsonl ${SLURM_CPUS_PER_TASK:-1}

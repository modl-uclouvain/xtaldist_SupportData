#!/bin/bash
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --output=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/stage2_solver/logs/%x_%j.out
#SBATCH --error=/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/stage2_solver/logs/%x_%j.err
# T2: row sets, inputs and adapter checks of u252 and g304 (rows.py, every row), then the T2 gate (tests/t2_check.py)
# and the T4 row pick. Production outputs: stage2_solver/rows/{u252,g304}{.csv,_inputs.pkl}.
source /path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/stage2_solver/slurm/env.sh
$PY -u rows.py --sets u252 g304 --n-jobs ${SLURM_CPUS_PER_TASK:-1}
$PY -u tests/t2_check.py rows

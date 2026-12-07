#!/usr/bin/env python3
"""Fast re-plot of Phase 6 RQ sweep from cached JSON."""

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent / "xtaldist-dev" / "src"))

from phase6_pca_shootout import _plot_rq_sweep, _json_safe, K_VALUES

FIGURES_DIR = _HERE / "figures"
JSON_PATH = _HERE / "figures" / "phase6_pca_shootout.json"

if not JSON_PATH.exists():
    JSON_PATH = _HERE.parent.parent / "elemental_embeddings_pipeline" / "figures" / "phase6_pca_shootout.json"

if not JSON_PATH.exists():
    raise FileNotFoundError(f"No cached JSON found at {JSON_PATH}")

with open(JSON_PATH) as fh:
    data = json.load(fh)

sweep_raw = data.get("rq_sweep", {})
if not sweep_raw:
    raise ValueError("No 'rq_sweep' data in JSON")

# Convert string keys (from JSON) to int keys
sweep = {}
for ds in sweep_raw:
    sweep[ds] = {}
    for k_str, entry in sweep_raw[ds].items():
        k_int = int(k_str)
        sweep[ds][k_int] = entry
        for rq in entry:
            if isinstance(entry[rq], dict):
                for key, val in entry[rq].items():
                    if isinstance(val, (int, float)):
                        entry[rq][key] = float(val)

print(f"Re-plotting from {JSON_PATH}")
_plot_rq_sweep(sweep, K_VALUES, FIGURES_DIR)
print("Done.")

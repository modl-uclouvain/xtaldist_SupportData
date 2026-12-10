"""Census of one l3 set from the cells already recomputed by lat_residual_all.py (2026-12-09), in the format of
census_l1_l3.py (row, category, old_*/new_*), with its classify() (same lattice: Lattice.find_mapping ltol 1e-2,
atol 0.5). Usage (from xtaldist_inv): python latfix_20261207/census_from_latres.py SET -> census/l3_<SET>.csv"""
import sys
import h5py
import numpy as np
import pandas as pd
sys.path[:0] = ["latfix_20261207", "latent", "common"]
from census_l1_l3 import classify  # noqa: E402
s = sys.argv[1]
P = ["a", "b", "c", "alpha", "beta", "gamma"]
with h5py.File(f"latent/l3/{s}/l3_cache.h5", "r") as f:
    old = f["lattice_params"][:].astype(np.float64)
new = pd.read_csv(f"latfix_20261207/flow/lat_residual/{s}.csv").set_index("row")[P].to_numpy()
rows = [dict(row=i, category=classify(old[i], new[i]), **{f"old_{k}": old[i, j] for j, k in enumerate(P)},
             **{f"new_{k}": new[i, j] for j, k in enumerate(P)}) for i in range(len(old))]
df = pd.DataFrame(rows)
cols = ["row", "category"] + [x for k in P for x in (f"old_{k}", f"new_{k}")]
df[cols].to_csv(f"latfix_20261207/census/l3_{s}.csv", index=False)
print(s, df.category.value_counts().to_dict())

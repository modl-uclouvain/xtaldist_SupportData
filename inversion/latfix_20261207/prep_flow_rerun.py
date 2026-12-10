"""Prepare the lattice-recovery rerun of one sampled set (latent/l3/<set>): the rows whose cell changes with the
revised recover_lattice (census_l1_l3.py: nan_to_cell, changed, cell_to_nan) plus 10 control rows with an unchanged
lattice (seed 0). Writes latfix_20261207/flow/<set>/: l3_cache_latfix.h5 (copy of the set's cache with lattice_params
replaced on the changed rows; every other row and dataset identical, checked), rows/rerun_rows.json, rows/c<NN>.npy
(10 rows per cell, as the original runs) and cells.txt.
Usage (from xtaldist_inv): python latfix_20261207/prep_flow_rerun.py <set>
"""
import json
import shutil
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

S = sys.argv[1]
SRC = Path(f"latent/l3/{S}/l3_cache.h5")
OUT = Path(f"latfix_20261207/flow/{S}")
cen = pd.read_csv(f"latfix_20261207/census/l3_{S}.csv").set_index("row")
changed = sorted(int(r) for r in cen.index[cen.category.isin(["nan_to_cell", "changed", "cell_to_nan"])])
rng = np.random.default_rng(0)
same = cen.index[cen.category == "same"].to_numpy()
control = sorted(int(r) for r in rng.choice(same, min(10, len(same)), replace=False))
(OUT / "rows").mkdir(parents=True, exist_ok=True)
dst = OUT / "l3_cache_latfix.h5"
shutil.copyfile(SRC, dst)
newp = cen[[f"new_{k}" for k in ("a", "b", "c", "alpha", "beta", "gamma")]].to_numpy(np.float64)
with h5py.File(dst, "r+") as f:
    for r in changed:
        f["lattice_params"][r] = newp[cen.index.get_loc(r)].astype(np.float32)
with h5py.File(SRC, "r") as a, h5py.File(dst, "r") as b:
    for k in a:
        if k != "lattice_params":
            assert np.array_equal(a[k][:], b[k][:], equal_nan=True), k
    x, y = a["lattice_params"][:], b["lattice_params"][:]
    diff = np.where(~((x == y) | (np.isnan(x) & np.isnan(y))).all(1))[0]
    assert set(diff.tolist()) <= set(changed), "rows outside the changed set differ"
json.dump({"changed": changed, "control": control, "census": cen.category.value_counts().to_dict()},
          open(OUT / "rows" / "rerun_rows.json", "w"), indent=1)
allr = sorted(changed + control)
cells = []
for i in range(0, len(allr), 10):
    c = f"{i // 10:02d}"
    np.save(OUT / "rows" / f"c{c}.npy", np.array(allr[i:i + 10], np.int64)); cells.append(c)
(OUT / "cells.txt").write_text(" ".join(cells) + "\n")
print(f"{S}: {len(changed)} changed + {len(control)} control rows in {len(cells)} cells -> {OUT}")

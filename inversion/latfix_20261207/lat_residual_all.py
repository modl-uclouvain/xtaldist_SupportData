"""Lattice residual and cell of every sampled vector with the revised recover_lattice (volume from R), 2026-12-09.

For each set, recover() of latent/l1_make_noisy_cache.py (the function of the lattice-recovery rerun) on every
r_vector of latent/l3/<set>/l3_cache.h5 -> latfix_20261207/flow/lat_residual/<set>.csv (row, lat_residual, a..gamma).
For sets with a rerun cache (latfix_20261207/flow/<set>/l3_cache_latfix.h5) the recovered cells are checked against
that cache (both NaN or equal within 1e-3). Usage (from xtaldist_inv): python latfix_20261207/lat_residual_all.py SET...
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path[:0] = ["latent", "common"]
from l1_make_noisy_cache import recover  # noqa: E402

OUT = Path("latfix_20261207/flow/lat_residual")
OUT.mkdir(parents=True, exist_ok=True)
for s in sys.argv[1:]:
    with h5py.File(f"latent/l3/{s}/l3_cache.h5", "r") as f:
        x = f["r_vector"][:].astype(np.float64)
    with ProcessPoolExecutor(32) as ex:
        lat = list(ex.map(recover, x, chunksize=4))
    p = np.array([l[0] for l in lat], np.float64)
    df = pd.DataFrame(p, columns=["a", "b", "c", "alpha", "beta", "gamma"])
    df.insert(0, "lat_residual", [l[1] for l in lat])
    df.insert(0, "row", np.arange(len(x)))
    lf = Path(f"latfix_20261207/flow/{s}/l3_cache_latfix.h5")
    if lf.exists():
        with h5py.File(lf, "r") as f:
            q = f["lattice_params"][:].astype(np.float64)
        ok = (np.isnan(p) & np.isnan(q)) | (np.abs(p - q) < 1e-3)
        bad = int((~ok.all(1)).sum())
        print(f"{s}: cells differing from the rerun cache: {bad}", flush=True)
    df.to_csv(OUT / f"{s}.csv", index=False)
    print(f"{s}: {len(df)} vectors, no cell {int(df['a'].isna().sum())}, lat_residual median "
          f"{np.nanmedian(df['lat_residual']):.4f}", flush=True)

"""Census of the cells that change with the revised recover_lattice (volume from R) for the noise test (L1) and the
sampled vectors (L3), before deciding which rows to rerun.

For every row of each cache: the cached cell (previous function, no exactness gate) against the cell returned now by
latent/l1_make_noisy_cache.recover (same function used to build these caches, revised 2026-12-08). Categories:
  nan_to_cell   no cell before, a cell now            changed   both present, different lattice (find_mapping, loose)
  same          both present, same lattice            cell_to_nan  a cell before, none now      nan_nan  none in both
Writes latfix_20261207/census/<name>.csv (row, old/new params, category) and prints the counts.
Usage (from xtaldist_inv): python latfix_20261207/census_l1_l3.py [n_jobs]
"""
import glob
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from pymatgen.core import Lattice

sys.path[:0] = ["latent", "common"]
from l1_make_noisy_cache import recover  # noqa: E402

OUT = Path("latfix_20261207/census")
L1_ROWS = np.sort(np.concatenate([np.load(p) for p in sorted(glob.glob("eval_sets/l1/test_l1_N*.npy"))]))
SETS = {f"l1_sigma{s}": (f"common/cache/l1/test_l1_sigma{s}_k50_cache.h5", L1_ROWS) for s in ("0.0", "0.01", "0.03", "0.1")}
for s in ("flow", "flow_t0.4", "flow_t0.4_s1", "flow_mp20_t0.4", "flow_mp20_t0.4_s1", "flow_mp20_t0.6",
          "flow_mp20_t0.6_s1", "gauss", "gauss660", "local", "local660"):
    SETS[f"l3_{s}"] = (f"latent/l3/{s}/l3_cache.h5", None)
SETS["l2_interpolation"] = ("latent/l2/l2_cache.h5", None)  # straight-line interpolation test, same recover()


def same(p, q):
    return Lattice.from_parameters(*p).find_mapping(Lattice.from_parameters(*q), ltol=1e-2, atol=0.5) is not None


def classify(old, new):
    a, b = np.isfinite(old).all(), np.isfinite(new).all()
    if not a and not b:
        return "nan_nan"
    if not a:
        return "nan_to_cell"
    if not b:
        return "cell_to_nan"
    return "same" if same(old, new) else "changed"


def main():
    nj = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    OUT.mkdir(parents=True, exist_ok=True)
    tot = []
    for name, (cache, rows) in SETS.items():
        if (OUT / f"{name}.csv").exists():
            d = pd.read_csv(OUT / f"{name}.csv")
        else:
            with h5py.File(cache, "r") as f:
                rows = np.arange(f["r_vector"].shape[0]) if rows is None else rows
                x = f["r_vector"][rows].astype(np.float64)
                old = f["lattice_params"][rows].astype(np.float64)
            with ProcessPoolExecutor(nj) as ex:
                new = np.array([l[0] for l in ex.map(recover, x, chunksize=4)], np.float64)
            cat = [classify(o, n) for o, n in zip(old, new)]
            d = pd.DataFrame({"row": rows, "category": cat})
            for i, k in enumerate(("a", "b", "c", "alpha", "beta", "gamma")):
                d[f"old_{k}"], d[f"new_{k}"] = old[:, i], new[:, i]
            d.to_csv(OUT / f"{name}.csv", index=False)
        c = d["category"].value_counts().to_dict()
        tot.append({"set": name, "rows": len(d), **c})
        print(name, len(d), c, flush=True)
    print(pd.DataFrame(tot).fillna(0).to_string(index=False))


if __name__ == "__main__":
    main()

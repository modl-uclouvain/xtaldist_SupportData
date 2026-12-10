"""L1 (COMPUTE_PLAN_20261121.md, decoding robustness): noisy copies of the k = 50 test cache.

Rows: the first 20 rows of each N = 2..12 of the stratified evaluation set (eval_sets/test_strat_n50_seed0_N*.npy),
220 rows, written to eval_sets/l1/test_l1_N*.npy. For sigma in SIGMAS: x' = x + sigma * s * eps, with s the
per-dimension standard deviation of R_ext over the test split and eps ~ N(0, 1) (one draw per row and level,
seed 1). The primitive cell is recovered again from the noisy lattice block, lattice AMD = x'[1+2k] * x'[2+2k:2+2k+k_lat],
taking the best-fit cell without the exactness gate of the cache build (a noisy lattice block is in general not
realisable); InsufficientSpectrumError -> NaN (no lattice). Labels (count, sg, wyckoff_hist, compositions) stay
those of the clean structure, so success is measured against the clean crystal.

Output: common/cache/l1/test_l1_sigma{sigma}_k50_cache.h5 (copy of the test cache with r_vector and lattice_params
replaced on the 220 rows). Run (orb_env, CPU): python l1_make_noisy_cache.py --n-jobs 32
"""
from __future__ import annotations

import argparse
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np

INV = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(INV / "common")]
CACHE = INV / "common" / "cache" / "test_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5"
OUT = INV / "common" / "cache" / "l1"
SIGMAS = (0.0, 0.01, 0.03, 0.1)  # 0.0: control (clean vector, cell recovered again without the exactness gate)
K, KLAT = 50, 50
NS = range(2, 13)
PER_N = 20


def recover(x):
    from lattice_recovery import lattice_params_from_cell, recover_lattice_from_amd
    from xtaldist.lattice import InsufficientSpectrumError
    target = x[1 + 2 * K] * x[2 + 2 * K:2 + 2 * K + KLAT]
    try:
        # 2026-12-08: the primitive volume is part of R (lc_lat = V^(1/3)), as in the cache builder
        cell, res = recover_lattice_from_amd(np.asarray(target, float), volume=float(x[1 + 2 * K]) ** 3)
        return lattice_params_from_cell(cell).astype(np.float32), float(res)
    except InsufficientSpectrumError:
        return np.full(6, np.nan, np.float32), float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=32)
    ap.add_argument("--sigmas", type=float, nargs="+", default=list(SIGMAS))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for n in NS:
        r = np.load(INV / "eval_sets" / f"test_strat_n50_seed0_N{n:02d}.npy")[:PER_N]
        np.save(INV / "eval_sets" / "l1" / f"test_l1_N{n:02d}.npy", r)
        rows += list(map(int, r))
    rows = np.array(sorted(rows))
    with h5py.File(CACHE, "r") as f:
        s = f["r_vector"][:].astype(np.float64).std(0)
        x0 = f["r_vector"][rows].astype(np.float64)
    for sigma in args.sigmas:
        rng = np.random.default_rng(1)
        x = x0 + sigma * s * rng.standard_normal(x0.shape)
        with ProcessPoolExecutor(args.n_jobs) as ex:
            lat = list(ex.map(recover, x, chunksize=4))
        fp = OUT / f"test_l1_sigma{sigma}_k50_cache.h5"
        shutil.copy(CACHE, str(fp) + ".tmp")
        with h5py.File(str(fp) + ".tmp", "r+") as f:
            for j, i in enumerate(rows):
                f["r_vector"][i] = x[j].astype(f["r_vector"].dtype)
                f["lattice_params"][i] = lat[j][0]
            f.attrs["l1_sigma"] = sigma
            f.attrs["l1_rows"] = rows
        Path(str(fp) + ".tmp").rename(fp)
        res = np.array([l[1] for l in lat])
        print(f"sigma {sigma}: {len(rows)} rows, no lattice {int(np.isnan(res).sum())}, "
              f"recovery residual median {np.nanmedian(res):.3g}", flush=True)


if __name__ == "__main__":
    main()

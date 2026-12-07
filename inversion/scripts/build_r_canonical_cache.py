"""Build HDF5 caches with 107-dim R_CANONICAL features (k=50, w_chem=0.5, lc scale).

Reads structures from alex_mp_20 parquet files in chunks, computes R_CANONICAL
features per chunk, and writes each chunk to HDF5 immediately.  The file is
pre-allocated and a `done_chunks` dataset tracks progress, so interrupted runs
resume from the last completed chunk.

Output files:
  cache/train_r_canonical_k50_cache.h5
  cache/val_r_canonical_k50_cache.h5
  cache/test_r_canonical_k50_cache.h5

Usage (xtaldist_env, shared partition, ~32 CPUs):
  python build_r_canonical_cache.py --split val --n-jobs 32
  python build_r_canonical_cache.py --split train --n-jobs 32 --chunk-size 10000
  python build_r_canonical_cache.py --split val --n-jobs 4 --limit 500   # quick test
"""

from __future__ import annotations

import argparse
import sys
import math
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_ND = _ROOT.parent / "xtaldist-dev" / "benchmarks" / "novelty_distance"
sys.path.insert(0, str(_ND))
sys.path.insert(0, str(_ROOT.parent / "xtaldist-dev" / "src"))

from ndutils.paths import STATIC_EMB_H5
from ndutils.rfeatures import load_static_embeddings, r_feature_matrix

K = 50
W_CHEM = 0.5
SCALE = "lc"
R_DIM = 2 * K + 7  # 107

PARQUET_DIR = _ROOT / "data" / "alex_mp_20"
CACHE_DIR = _ROOT / "cache"

OUT_CACHES = {
    "train": CACHE_DIR / "train_r_canonical_k50_cache.h5",
    "val":   CACHE_DIR / "val_r_canonical_k50_cache.h5",
    "test":  CACHE_DIR / "test_r_canonical_k50_cache.h5",
}


def structs_and_labels_from_rows(rows_df):
    """Convert a dataframe slice into (structs, counts, sg_ints, lattice_params)."""
    from pymatgen.core import Structure, Lattice
    from pymatgen.symmetry.groups import SpaceGroup
    structs, counts, sg_ints, lp_list = [], [], [], []
    for _, row in rows_df.iterrows():
        try:
            cell = np.array([list(v) for v in row["cell"]], dtype=float)
            positions = np.array([list(v) for v in row["positions"]], dtype=float)
            atomic_numbers = np.array(row["atomic_numbers"], dtype=int)
            s = Structure(lattice=Lattice(cell), species=atomic_numbers,
                          coords=positions, coords_are_cartesian=True)
            structs.append(s)
            counts.append(len(atomic_numbers))
            sg_ints.append(SpaceGroup(row["space_group"]).int_number)
            lp_list.append(list(s.lattice.parameters))
        except Exception:
            structs.append(None)
            counts.append(0)
            sg_ints.append(1)
            lp_list.append([0.0] * 6)
    return (structs,
            np.array(counts, dtype=np.int32),
            np.array(sg_ints, dtype=np.int32),
            np.array(lp_list, dtype=np.float32))


def init_h5(path, n_total, r_dim, n_chunks):
    """Pre-allocate h5 file with all datasets + done_chunks tracker."""
    with h5py.File(path, "w") as f:
        f.create_dataset("r_vector",      shape=(n_total, r_dim), dtype="float32", fillvalue=np.nan,
                         chunks=(min(1000, n_total), r_dim))
        f.create_dataset("count",         shape=(n_total,), dtype="int32",   fillvalue=0)
        f.create_dataset("sg",            shape=(n_total,), dtype="int32",   fillvalue=0)
        f.create_dataset("lattice_params",shape=(n_total, 6), dtype="float32", fillvalue=0.0)
        f.create_dataset("done_chunks",   shape=(n_chunks,), dtype="bool",   fillvalue=False)
        f.attrs["k"] = K
        f.attrs["w_chem"] = W_CHEM
        f.attrs["scale"] = SCALE
        f.attrs["r_dim"] = r_dim
        f.attrs["n_total"] = n_total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val", "test"], required=True)
    ap.add_argument("--n-jobs", type=int, default=32)
    ap.add_argument("--chunk-size", type=int, default=10_000)
    ap.add_argument("--limit", type=int, default=None,
                    help="Process only the first N structures (for testing)")
    ap.add_argument("--out", type=Path, default=None,
                    help="Override output path (useful for test runs)")
    args = ap.parse_args()

    out_path = args.out if args.out else OUT_CACHES[args.split]
    parquet_path = PARQUET_DIR / f"{args.split}.parquet"

    print(f"Reading {parquet_path} ...")
    df = pd.read_parquet(parquet_path)
    if args.limit:
        df = df.iloc[: args.limit]
    n_total = len(df)
    n_chunks = math.ceil(n_total / args.chunk_size)
    print(f"  {n_total} structures, {n_chunks} chunks of {args.chunk_size}")

    # Create or validate h5 file
    if out_path.exists():
        with h5py.File(out_path, "r") as f:
            cached_n = f.attrs.get("n_total", 0)
            if "done_chunks" not in f:
                # Old-format cache (no checkpointing) — treat as complete if full
                old_n = f["r_vector"].shape[0] if "r_vector" in f else 0
                if old_n == n_total:
                    print(f"{out_path} complete (old format, {old_n} rows); skipping.")
                    return
                print(f"Old-format cache with {old_n} rows (expected {n_total}); reinitialising.")
                out_path.unlink()
                done = np.zeros(n_chunks, dtype=bool)
                init_h5(out_path, n_total, R_DIM, n_chunks)
            else:
                done = f["done_chunks"][:].copy()
        if cached_n != n_total:
            print(f"WARNING: cached n_total={cached_n} != {n_total}; reinitialising.")
            out_path.unlink()
            done = np.zeros(n_chunks, dtype=bool)
            init_h5(out_path, n_total, R_DIM, n_chunks)
        else:
            n_done = int(done.sum())
            if n_done == n_chunks:
                print(f"{out_path} already complete ({n_done}/{n_chunks} chunks); skipping.")
                return
            print(f"Resuming: {n_done}/{n_chunks} chunks already done.")
    else:
        done = np.zeros(n_chunks, dtype=bool)
        init_h5(out_path, n_total, R_DIM, n_chunks)

    emb = load_static_embeddings(STATIC_EMB_H5)

    for ci in range(n_chunks):
        if done[ci]:
            continue
        start = ci * args.chunk_size
        end = min(start + args.chunk_size, n_total)
        chunk_df = df.iloc[start:end]
        print(f"  Chunk {ci+1}/{n_chunks} [{start}:{end}] ...")

        structs, counts, sg_ints, lp = structs_and_labels_from_rows(chunk_df)
        F = r_feature_matrix(structs, emb, k=K, w_chem=W_CHEM, scale=SCALE,
                             n_jobs=args.n_jobs)

        with h5py.File(out_path, "a") as f:
            f["r_vector"][start:end] = F.astype(np.float32)
            f["count"][start:end]    = counts
            f["sg"][start:end]       = sg_ints
            f["lattice_params"][start:end] = lp
            f["done_chunks"][ci]     = True
            f.flush()

        n_ok = int(np.isfinite(F).all(axis=1).sum())
        print(f"    done  n_ok={n_ok}/{end-start}")

    with h5py.File(out_path, "a") as f:
        all_ok = int(np.isfinite(f["r_vector"][:]).all(axis=1).sum())
        f.attrs["n_ok"] = all_ok

    print(f"Wrote {out_path}  (r_dim={R_DIM}, n_ok={all_ok}/{n_total})")


if __name__ == "__main__":
    main()

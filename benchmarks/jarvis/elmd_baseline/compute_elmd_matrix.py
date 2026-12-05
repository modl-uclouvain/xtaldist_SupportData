#!/usr/bin/env python3
"""Compute a square N×N ElMD distance matrix for the locked 10K JARVIS subset.

Writes incrementally to disk via memmap so partial progress is saved if the
job is interrupted.  Uses a .state file to track completed rows and resume.

Usage:
    python compute_elmd_matrix.py [--input CSV] [--output-dir DIR] [--metric mod_petti]
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from ElMD import ElMD

_HERE = Path(__file__).resolve().parent
_DEFAULT_INPUT = _HERE / "subset_compositions.csv"
_DEFAULT_OUTPUT = _HERE / "results"
_DEFAULT_NAME = "jarvis_10k_elmd_dist_matrix"


def get_state_path(matrix_path: str) -> str:
    return matrix_path.replace(".npy", ".state")


def load_state(matrix_path: str) -> int:
    state_path = get_state_path(matrix_path)
    if not os.path.exists(state_path):
        return 0
    with open(state_path, "r") as f:
        line = f.read().strip()
        return int(line) if line else 0


def save_state(matrix_path: str, n_done: int) -> None:
    with open(get_state_path(matrix_path), "w") as f:
        f.write(f"{n_done}\n")


def compute_square_elmd_incremental(compositions, matrix_path, metric="mod_petti"):
    n = len(compositions)
    dtype = np.float32

    if os.path.exists(matrix_path):
        mm = np.load(matrix_path, mmap_mode="r+")
        if mm.shape != (n, n) or mm.dtype != dtype:
            raise ValueError(f"Existing matrix {matrix_path} has wrong shape/dtype.")
    else:
        mm = np.lib.format.open_memmap(matrix_path, mode="w+", dtype=dtype, shape=(n, n))
        mm[:] = 0.0
        mm.flush()

    n_done = load_state(matrix_path)
    if n_done > 0:
        print(f"Resuming from row {n_done} (out of {n})...")
    else:
        print(f"Starting fresh: {n} rows to compute.")

    for i in range(n_done, n):
        if i % 50 == 0:
            print(f"  Row {i}/{n}...")
        elmd_i = ElMD(compositions[i], metric=metric)
        for j in range(i + 1, n):
            d = elmd_i.elmd(compositions[j])
            mm[i, j] = d
            mm[j, i] = d
        mm[i, i] = 0.0
        mm.flush()
        save_state(matrix_path, i + 1)

    return mm


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=_DEFAULT_INPUT)
    p.add_argument("--output-dir", type=Path, default=_DEFAULT_OUTPUT)
    p.add_argument("--name", type=str, default=_DEFAULT_NAME)
    p.add_argument("--metric", type=str, default="mod_petti")
    p.add_argument("--normalize", action="store_true", default=True,
                   help="Apply d/(1+d) normalisation (default: True)")
    p.add_argument("--no-normalize", dest="normalize", action="store_false")
    p.add_argument("--chunk-start", type=int, default=0)
    p.add_argument("--chunk-end", type=int, default=10000)
    args = p.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(
        args.input,
        skiprows=range(1, args.chunk_start + 1),
        nrows=args.chunk_end - args.chunk_start,
    )
    compositions = list(df["formula"])
    n = len(compositions)
    print(f"{n} compositions loaded (rows {args.chunk_start}-{args.chunk_end - 1})")

    matrix_path = str(args.output_dir / f"{args.name}.npy")
    print(f"Matrix: {matrix_path}")
    print(f"Computing {n}x{n} ElMD matrix (metric={args.metric})...")
    mat = compute_square_elmd_incremental(compositions, matrix_path, metric=args.metric)

    if args.normalize:
        print("Normalizing: d / (1 + d)...")
        BLOCK = 1000
        for i_start in range(0, n, BLOCK):
            i_end = min(i_start + BLOCK, n)
            mat[i_start:i_end, :] = mat[i_start:i_end, :] / (1.0 + mat[i_start:i_end, :])
        mat.flush()

    labels_path = str(args.output_dir / f"{args.name}_labels.csv")
    pd.Series(compositions, name="formula").to_csv(labels_path, index=True)
    print(f"Saved labels: {labels_path}")

    state_path = get_state_path(matrix_path)
    if os.path.exists(state_path):
        os.remove(state_path)

    print(f"\nDone. Shape: {mat.shape}, range: [{np.nanmin(mat):.4f}, {np.nanmax(mat):.4f}]")


if __name__ == "__main__":
    main()

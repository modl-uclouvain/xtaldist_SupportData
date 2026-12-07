#!/usr/bin/env python3
"""Append Gaussian descriptors to existing H5 cache files.

This script computes Gaussian antistructure descriptors for each structure
in a parquet file and stores them as a new `gaussian_descriptors` dataset
in the corresponding H5 cache file. The existing `r_vector` dataset is NOT
modified — the descriptors are stored separately and concatenated at load
time by the dataset classes.

Usage:
    python append_gaussian_descriptors.py \
        --parquet /path/to/alex_mp_train.parquet \
        --cache /path/to/train_cache.h5 \
        --embedding mattervial_pca \
        --pca_dim 40 \
        --k 200 --k_lat 200 \
        --workers 8
"""

import argparse
import os
import sys
import multiprocessing as mp
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from tqdm import tqdm

os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "xtaldist-dev" / "src"))

from pymatgen.core import Structure, Lattice

from xtaldist.embeddings import load_embeddings, Embedding
from xtaldist.io import structure_site_embeddings
from xtaldist.gaussian import compute_gaussian_block, DEFAULT_SIGMAS
from xtaldist.representation import structure_to_rep_late_fusion


_WORKER_STATE = {}


def _worker_init(embedding, pca_dim, h5_path, k, k_lat):
    _WORKER_STATE["embedding"] = embedding
    _WORKER_STATE["pca_dim"] = pca_dim
    _WORKER_STATE["h5_path"] = h5_path
    _WORKER_STATE["k"] = k
    _WORKER_STATE["k_lat"] = k_lat
    _WORKER_STATE["element_dict"] = None
    _WORKER_STATE["element_dict"] = _load_embeddings()


def _load_embeddings():
    emb = Embedding(_WORKER_STATE["embedding"])
    kwargs = {}
    if _WORKER_STATE["embedding"] in ("mattervial", "mattervial_pca"):
        if _WORKER_STATE["h5_path"]:
            kwargs["h5_path"] = Path(_WORKER_STATE["h5_path"])
    if _WORKER_STATE["embedding"] in ("mattervial_pca", "substitution_pca"):
        kwargs["pca_dim"] = _WORKER_STATE["pca_dim"]
    return load_embeddings(emb, **kwargs)


def _compute_gaussian_worker(task):
    idx, cell_raw, positions_raw, atomic_numbers_raw = task
    try:
        cell = np.array([list(v) for v in cell_raw], dtype=float)
        positions = np.array([list(v) for v in positions_raw], dtype=float)
        atomic_numbers = np.array(atomic_numbers_raw, dtype=int)
        structure = Structure(
            lattice=Lattice(cell),
            species=atomic_numbers,
            coords=positions,
            coords_are_cartesian=True,
        )
        emb_dict = _WORKER_STATE["element_dict"]
        site_emb = structure_site_embeddings(structure, emb_dict)

        from xtaldist.amd import compute_amd
        from xtaldist.augmented import build_augmented
        aug = build_augmented(structure.cart_coords, site_emb, 0.0)
        a0 = float(compute_amd(structure, aug, 1, w_chem=0.0)[0])

        gauss = compute_gaussian_block(structure, site_emb, scale=a0)
        return idx, gauss.astype(np.float32), None
    except Exception as e:
        return idx, None, str(e)


def append_gaussian_descriptors(parquet_path, cache_path, embedding, pca_dim,
                                h5_path, k, k_lat, workers, batch_size=512):
    print(f"Loading parquet: {parquet_path}")
    df = pd.read_parquet(parquet_path, columns=["positions", "cell", "atomic_numbers"])
    df = df[df["atomic_numbers"].apply(len) >= 2].reset_index(drop=True)
    n = len(df)
    print(f"  {n} structures (after >= 2 atom filter)")

    with h5py.File(cache_path, "r") as f:
        cache_n = f["r_vector"].shape[0]
        if cache_n != n:
            raise ValueError(f"Parquet has {n} structures but cache has {cache_n}")
        if "gaussian_descriptors" in f:
            existing = f["gaussian_descriptors"]
            if existing.shape[0] != n:
                raise ValueError(f"gaussian_descriptors has {existing.shape[0]} rows, expected {n}")
            row_sums = np.abs(existing[:]).sum(axis=1)
            n_filled = int(np.sum(row_sums > 0))
            if n_filled == n:
                print(f"  gaussian_descriptors already fully populated ({n}/{n}), skipping")
                return
            print(f"  gaussian_descriptors partially filled ({n_filled}/{n}), resuming for {n - n_filled} structures")
            missing_mask = row_sums == 0
        else:
            missing_mask = None

    emb = Embedding(embedding)
    kwargs = {}
    if embedding in ("mattervial", "mattervial_pca"):
        if h5_path:
            kwargs["h5_path"] = Path(h5_path)
    if embedding in ("mattervial_pca", "substitution_pca"):
        kwargs["pca_dim"] = pca_dim
    element_dict = load_embeddings(emb, **kwargs)
    d_emb = next(iter(element_dict.values())).shape[0]
    gauss_dim = len(DEFAULT_SIGMAS) * d_emb
    print(f"  Gaussian descriptor dim: {gauss_dim} ({len(DEFAULT_SIGMAS)} sigmas x {d_emb} embedding dims)")

    if missing_mask is not None:
        indices_to_compute = np.flatnonzero(missing_mask).tolist()
    else:
        indices_to_compute = list(range(n))
    n_todo = len(indices_to_compute)
    print(f"  Computing Gaussian descriptors for {n_todo} structures")

    tasks = (
        (idx, df.iat[idx, df.columns.get_loc("cell")],
         df.iat[idx, df.columns.get_loc("positions")],
         df.iat[idx, df.columns.get_loc("atomic_numbers")])
        for idx in indices_to_compute
    )

    init_args = (embedding, pca_dim, h5_path, k, k_lat)

    with h5py.File(cache_path, "a") as h5f:
        if "gaussian_descriptors" in h5f:
            gauss_ds = h5f["gaussian_descriptors"]
        else:
            gauss_ds = h5f.create_dataset(
                "gaussian_descriptors", shape=(n, gauss_dim),
                dtype="float32", fillvalue=0,
            )

        write_batch = []

        def _flush(batch):
            for r in batch:
                idx, gauss, err = r
                if gauss is None:
                    print(f"  Error computing Gaussian for structure {idx}: {err}")
                    continue
                gauss_ds[idx] = gauss

        with mp.Pool(
            processes=workers,
            initializer=_worker_init,
            initargs=init_args,
        ) as pool:
            pbar = tqdm(total=n_todo, desc="Computing Gaussian descriptors")
            for result in pool.imap_unordered(_compute_gaussian_worker, tasks, chunksize=8):
                write_batch.append(result)
                pbar.update(1)
                if len(write_batch) >= batch_size:
                    _flush(write_batch)
                    h5f.flush()
                    write_batch = []
            if write_batch:
                _flush(write_batch)
                h5f.flush()
            pbar.close()

    print(f"Done. Gaussian descriptors appended to {cache_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Append Gaussian descriptors to H5 cache")
    parser.add_argument("--parquet", type=Path, required=True, help="Path to alexandria parquet file")
    parser.add_argument("--cache", type=Path, required=True, help="Path to H5 cache file")
    parser.add_argument("--embedding", type=str, default="mattervial_pca",
                        help="Element embedding type (must match cache)")
    parser.add_argument("--pca_dim", type=int, default=40, help="PCA dimension for embedding")
    parser.add_argument("--h5_path", type=str, default=None, help="Path to embedding h5 file")
    parser.add_argument("--k", type=int, default=200)
    parser.add_argument("--k_lat", type=int, default=200)
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def main():
    args = parse_args()
    append_gaussian_descriptors(
        parquet_path=args.parquet,
        cache_path=args.cache,
        embedding=args.embedding,
        pca_dim=args.pca_dim,
        h5_path=args.h5_path,
        k=args.k,
        k_lat=args.k_lat,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()

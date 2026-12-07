#!/usr/bin/env python3
"""
E5 Task 3c: Compression sweep — embedding × method × dim × formula source grid.

For each (embedding_type, method, dim, formula_source) combination:
  1. Load elemental embeddings (PCA, JL, or full).
  2. Compute composition descriptors c = sum_i count_i * emb_i for each formula.
  3. Attempt recovery: solve for count vector from c.
     - Full-D: least-squares pinv (exact if embeddings are independent).
     - Compressed: NNLS (non-negative least squares).
  4. Metrics: recovery error, collision rate, min Euclidean separation.

Checkpointed: writes incremental CSV rows after each grid point.

Usage:
    python run_compression_sweep.py [--resume] [--checkpoint-dir ../results/]
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from joblib import Parallel, delayed

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent.parent.parent.parent / "xtaldist-dev" / "src"
sys.path.insert(0, str(_SRC))
sys.path.insert(0, str(_HERE.parent.parent.parent))

from xtaldist.embeddings import Embedding, load_embeddings  # noqa: E402
from common.data_loading import ELEMENT_LIST, ELEMENT_TO_IDX  # noqa: E402

logger = logging.getLogger("task3c")

# Grid definition: (embedding_type, method, dim, formula_source)
EMBEDDING_TYPES = ["substitution", "mattervial"]
COMPRESSION_METHODS = ["pca", "jl", "jl_sparse", "nmf", "full"]
COMPRESS_DIMS = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, None]
FORMULA_SOURCES = ["synthetic", "real"]


def build_embedding_matrix(emb_dict: dict[str, np.ndarray]) -> np.ndarray:
    dim = next(iter(emb_dict.values())).shape[0]
    mat = np.zeros((len(ELEMENT_LIST), dim), dtype=np.float64)
    for elem, vec in emb_dict.items():
        if elem in ELEMENT_TO_IDX:
            mat[ELEMENT_TO_IDX[elem]] = vec
    return mat


def compute_composition_descriptors(
    count_vectors: np.ndarray, emb_matrix: np.ndarray
) -> np.ndarray:
    return count_vectors @ emb_matrix


def recover_counts_pinv(c: np.ndarray, emb_matrix: np.ndarray) -> np.ndarray:
    pinv = np.linalg.pinv(emb_matrix)
    return c @ pinv


def _nnls_batch(indices, c, E_T, max_iter):
    """Solve NNLS for a batch of formulas."""
    n_elem = E_T.shape[1]
    out = np.zeros((len(indices), n_elem), dtype=np.float64)
    for j, i in enumerate(indices):
        out[j], _ = nnls(E_T, c[i], maxiter=max_iter)
    return out


def recover_counts_nnls(
    c: np.ndarray, emb_matrix: np.ndarray, n_jobs: int = 1
) -> np.ndarray:
    """Parallel NNLS using joblib processes.

    Each formula's NNLS solve is independent; we batch them into chunks
    to amortize process-spawn overhead.
    """
    n = c.shape[0]
    n_elem = emb_matrix.shape[0]
    E_T = emb_matrix.T
    max_iter = max(3 * n_elem, 10000)

    if n_jobs <= 1:
        recovered = np.zeros((n, n_elem), dtype=np.float64)
        for i in range(n):
            recovered[i], _ = nnls(E_T, c[i], maxiter=max_iter)
        return recovered

    # Split into batches of ~200 per worker to reduce overhead
    batch_size = max(1, n // (n_jobs * 4))
    batches = [list(range(i, min(i + batch_size, n)))
               for i in range(0, n, batch_size)]

    results = Parallel(n_jobs=n_jobs, prefer="processes")(
        delayed(_nnls_batch)(batch, c, E_T, max_iter) for batch in batches
    )
    return np.concatenate(results)


def compute_metrics(
    true_counts: np.ndarray,
    rec_counts: np.ndarray,
    descriptors: np.ndarray,
) -> dict:
    errors = np.max(np.abs(true_counts - rec_counts), axis=1)
    exact = np.mean(errors < 0.5)
    mse = float(np.mean((true_counts - rec_counts) ** 2))

    n = len(descriptors)
    if n > 10000:
        idx = np.random.default_rng(42).choice(n, 10000, replace=False)
        sample = descriptors[idx]
    else:
        sample = descriptors

    min_dist = np.inf
    chunk = 500
    for i in range(0, len(sample), chunk):
        end = min(i + chunk, len(sample))
        diffs = sample[i:end, None, :] - sample[None, :, :]
        dists = np.linalg.norm(diffs, axis=2)
        # Mask the true self-pair for each row k in this chunk: global index i+k,
        # which sits at column (i+k) regardless of chunk offset.
        rows = np.arange(end - i)
        dists[rows, i + rows] = np.inf
        min_dist = min(min_dist, float(dists.min()))

    return {
        "mean_max_abs_error": float(np.mean(errors)),
        "median_max_abs_error": float(np.median(errors)),
        "exact_recovery_rate": float(exact),
        "mse": mse,
        "min_separation": min_dist,
    }


def load_for_grid(
    emb_type: str, method: str, dim: int | None
) -> tuple[dict[str, np.ndarray], str]:
    """Load embeddings for a grid point. Returns (emb_dict, label)."""
    if method == "full":
        if emb_type == "substitution":
            return load_embeddings(Embedding.SUBSTITUTION), "full"
        return load_embeddings(Embedding.MATTERVIAL), "full"
    elif method == "pca":
        if emb_type == "substitution":
            return load_embeddings(Embedding.SUBSTITUTION_PCA, pca_dim=dim), f"pca{dim}"
        return load_embeddings(Embedding.MATTERVIAL_PCA, pca_dim=dim), f"pca{dim}"
    elif method == "jl":
        if emb_type == "substitution":
            return load_embeddings(Embedding.SUBSTITUTION_JL, jl_dim=dim), f"jl{dim}"
        return load_embeddings(Embedding.MATTERVIAL_JL, jl_dim=dim), f"jl{dim}"
    elif method == "jl_sparse":
        if emb_type == "substitution":
            return load_embeddings(Embedding.SUBSTITUTION_JL, jl_dim=dim, sparse=True), f"jls{dim}"
        return load_embeddings(Embedding.MATTERVIAL_JL, jl_dim=dim, sparse=True), f"jls{dim}"
    elif method == "nmf":
        if emb_type == "substitution":
            return load_embeddings(Embedding.SUBSTITUTION_NMF, nmf_dim=dim), f"nmf{dim}"
        return load_embeddings(Embedding.MATTERVIAL_NMF, nmf_dim=dim), f"nmf{dim}"
    raise ValueError(f"Unknown method: {method}")


def main():
    parser = argparse.ArgumentParser(description="E5 Task 3c: compression sweep")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint-dir", type=str, default="../results")
    parser.add_argument("--synthetic-path", type=str, default="../results/synthetic_formulas.npz")
    parser.add_argument("--real-path", type=str, default="../results/real_compositions.npz")
    parser.add_argument("--n-jobs", type=int, default=1, help="Parallel jobs for NNLS")
    parser.add_argument("--real-subsample", type=int, default=None,
                        help="Subsample real formulas to this many (default: use all)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    csv_path = ckpt_dir / "task3c_compression_sweep.csv"

    done: set = set()
    if args.resume and csv_path.exists():
        existing = pd.read_csv(csv_path)
        done = set(zip(
            existing["embedding"], existing["method"],
            existing["dim"].astype(str), existing["formula_source"]
        ))
        logger.info(f"Resuming: {len(done)} grid points done")

    logger.info("Loading formula sources ...")
    syn_data = np.load(args.synthetic_path, allow_pickle=True)
    syn_counts = syn_data["count_vectors"]
    syn_types = syn_data["formula_type"]
    logger.info(f"  Synthetic: {len(syn_counts)} formulas")

    real_data = np.load(args.real_path, allow_pickle=True)
    real_counts = real_data["count_vectors"]
    logger.info(f"  Real: {len(real_counts)} formulas")

    if args.real_subsample is not None and len(real_counts) > args.real_subsample:
        idx = np.random.default_rng(42).choice(len(real_counts), args.real_subsample, replace=False)
        real_counts = real_counts[idx]
        logger.info(f"  Real subsampled to {len(real_counts)} formulas")

    formula_data = {
        "synthetic": (syn_counts, syn_types),
        "real": (real_counts, None),
    }

    results = []
    t_start = time.time()

    for emb_type in EMBEDDING_TYPES:
        for method in COMPRESSION_METHODS:
            for dim in COMPRESS_DIMS:
                if method == "full" and dim is not None:
                    continue
                if method != "full" and dim is None:
                    continue

                for source in FORMULA_SOURCES:
                    key = (emb_type, method, str(dim), source)
                    if key in done:
                        continue

                    t0 = time.time()
                    try:
                        emb_dict, dim_label = load_for_grid(emb_type, method, dim)
                        emb_matrix = build_embedding_matrix(emb_dict)
                        actual_dim = emb_matrix.shape[1]

                        counts, ftypes = formula_data[source]
                        descriptors = compute_composition_descriptors(counts, emb_matrix)

                        if dim is None:
                            rec_counts = recover_counts_pinv(descriptors, emb_matrix)
                        else:
                            rec_counts = recover_counts_nnls(descriptors, emb_matrix, n_jobs=args.n_jobs)

                        metrics = compute_metrics(counts, rec_counts, descriptors)

                        row = {
                            "embedding": emb_type,
                            "method": method,
                            "dim": str(dim),
                            "actual_dim": actual_dim,
                            "formula_source": source,
                            "n_formulas": len(counts),
                            "time_s": time.time() - t0,
                            **metrics,
                        }

                        if source == "synthetic" and ftypes is not None:
                            for ftype in ["binary", "ternary", "quaternary"]:
                                mask = ftypes == ftype
                                if mask.sum() > 0:
                                    sub_metrics = compute_metrics(
                                        counts[mask], rec_counts[mask], descriptors[mask]
                                    )
                                    row[f"{ftype}_exact_rate"] = sub_metrics["exact_recovery_rate"]
                                    row[f"{ftype}_mean_err"] = sub_metrics["mean_max_abs_error"]

                        results.append(row)
                        logger.info(
                            f"  {emb_type}/{dim_label}/{source}: "
                            f"exact={metrics['exact_recovery_rate']:.3f} "
                            f"min_sep={metrics['min_separation']:.4f} "
                            f"({time.time()-t0:.1f}s)"
                        )

                    except Exception as e:
                        logger.error(f"  Failed {key}: {e}")
                        results.append({
                            "embedding": emb_type,
                            "method": method,
                            "dim": str(dim),
                            "formula_source": source,
                            "error": str(e),
                            "time_s": time.time() - t0,
                        })

                    # Append new rows to existing CSV (preserves resumed data)
                    if csv_path.exists():
                        old_df = pd.read_csv(csv_path)
                        pd.concat([old_df, pd.DataFrame(results)], ignore_index=True).to_csv(csv_path, index=False)
                    else:
                        pd.DataFrame(results).to_csv(csv_path, index=False)
                    results = []

    # Write any remaining results
    if results:
        if csv_path.exists():
            old_df = pd.read_csv(csv_path)
            df = pd.concat([old_df, pd.DataFrame(results)], ignore_index=True)
        else:
            df = pd.DataFrame(results)
    else:
        df = pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame()
    df.to_csv(csv_path, index=False)
    logger.info("=" * 60)
    logger.info(f"Grid points: {len(df)}")
    logger.info(f"Total time: {(time.time() - t_start)/60:.1f} min")
    logger.info(f"Results: {csv_path}")


if __name__ == "__main__":
    main()

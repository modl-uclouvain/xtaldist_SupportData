#!/usr/bin/env python3
"""
E5 Task 4: Vacancy/disorder composition recovery.

Given real compositions as realistic starting points, generate vacancy-
perturbed stoichiometries by reducing one or more element counts by a
fractional amount (e.g., SiO2 → SiO1.95, or multi-vacancy SiO2 → Si0.9O1.8).
Then embed the perturbed composition and attempt exact recovery via NNLS.

The objective is to recover the *perturbed* (defective) stoichiometry exactly,
proving that the embedding supports non-stoichiometric compositions.

Grid: embedding × compression_method × dim × vacancy_fraction × n_vacant_elements

Metrics:
  - exact recovery rate of perturbed counts (max abs error < 0.5)
  - mean / median max abs error
  - per-formula-type breakdown (binary … senary)

Usage:
    python run_task4.py [--n-queries 50000] [--n-ref 100000]
           [--vacancy-fractions 0.05,0.10,0.15,0.20,0.25,0.30,0.50]
           [--max-vacant 3]
           [--checkpoint-dir results/] [--resume] [--n-jobs 32]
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

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent.parent.parent / "xtaldist-dev" / "src"
sys.path.insert(0, str(_SRC))
sys.path.insert(0, str(_HERE.parent.parent))

from xtaldist.embeddings import Embedding, load_embeddings  # noqa: E402
from common.data_loading import ELEMENT_LIST, ELEMENT_TO_IDX  # noqa: E402

logger = logging.getLogger("task4")

# Grid definition
EMBEDDING_TYPES = ["substitution", "mattervial"]
COMPRESSION_METHODS = ["pca", "jl", "jl_sparse", "nmf", "coherence", "full"]
COMPRESS_DIMS = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, None]
COHERENCE_DIMS = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]


def build_embedding_matrix(emb_dict: dict[str, np.ndarray]) -> np.ndarray:
    dim = next(iter(emb_dict.values())).shape[0]
    mat = np.zeros((len(ELEMENT_LIST), dim), dtype=np.float64)
    for elem, vec in emb_dict.items():
        if elem in ELEMENT_TO_IDX:
            mat[ELEMENT_TO_IDX[elem]] = vec
    return mat


def load_for_grid(
    emb_type: str, method: str, dim: int | None,
    coherence_dir: Path | None = None,
) -> tuple[np.ndarray, str]:
    """Load embedding matrix for a grid point. Returns (emb_matrix, label).

    For 'coherence' method, loads the learned projection matrix from task3d.
    For other methods, loads element embeddings and builds the matrix.
    """
    if method == "coherence":
        if coherence_dir is None:
            raise ValueError("coherence_dir required for coherence method")
        npz_path = coherence_dir / f"coherence_projection_{emb_type}_k{dim}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"Coherence projection not found: {npz_path}")
        data = np.load(npz_path, allow_pickle=True)
        M = data["M_compressed"]  # (n_elements, k)
        return M, f"coh{dim}"

    if method == "full":
        if emb_type == "substitution":
            emb_dict = load_embeddings(Embedding.SUBSTITUTION)
        else:
            emb_dict = load_embeddings(Embedding.MATTERVIAL)
        return build_embedding_matrix(emb_dict), "full"
    elif method == "pca":
        if emb_type == "substitution":
            emb_dict = load_embeddings(Embedding.SUBSTITUTION_PCA, pca_dim=dim)
        else:
            emb_dict = load_embeddings(Embedding.MATTERVIAL_PCA, pca_dim=dim)
        return build_embedding_matrix(emb_dict), f"pca{dim}"
    elif method == "jl":
        if emb_type == "substitution":
            emb_dict = load_embeddings(Embedding.SUBSTITUTION_JL, jl_dim=dim)
        else:
            emb_dict = load_embeddings(Embedding.MATTERVIAL_JL, jl_dim=dim)
        return build_embedding_matrix(emb_dict), f"jl{dim}"
    elif method == "jl_sparse":
        if emb_type == "substitution":
            emb_dict = load_embeddings(Embedding.SUBSTITUTION_JL, jl_dim=dim, sparse=True)
        else:
            emb_dict = load_embeddings(Embedding.MATTERVIAL_JL, jl_dim=dim, sparse=True)
        return build_embedding_matrix(emb_dict), f"jls{dim}"
    elif method == "nmf":
        if emb_type == "substitution":
            emb_dict = load_embeddings(Embedding.SUBSTITUTION_NMF, nmf_dim=dim)
        else:
            emb_dict = load_embeddings(Embedding.MATTERVIAL_NMF, nmf_dim=dim)
        return build_embedding_matrix(emb_dict), f"nmf{dim}"
    raise ValueError(f"Unknown method: {method}")


def generate_vacancy_queries(
    ref_counts: np.ndarray,
    n_queries: int,
    vacancy_fraction: float,
    rng: np.random.Generator,
    max_vacant: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate vacancy-perturbed count vectors.

    Parameters
    ----------
    ref_counts : (n_ref, n_elem) array of clean composition count vectors
    n_queries : number of perturbed queries to generate
    vacancy_fraction : fractional reduction applied to each selected element
    rng : random generator
    max_vacant : maximum number of elements to perturb per composition

    Returns
    -------
    query_counts : (n_queries, n_elem) perturbed count vectors
    source_idx : (n_queries,) indices into ref_counts of the source compositions
    n_vacant : (n_queries,) number of elements actually perturbed per query
    """
    n_ref = len(ref_counts)
    if n_queries > n_ref:
        raise ValueError(f"n_queries ({n_queries}) cannot exceed n_ref ({n_ref})")
    source_idx = rng.choice(n_ref, size=n_queries, replace=False)
    query_counts = ref_counts[source_idx].copy()
    n_vacant = np.zeros(n_queries, dtype=int)

    for i in range(n_queries):
        present = np.where(query_counts[i] > 0)[0]
        if len(present) == 0:
            continue
        n_to_perturb = min(rng.integers(1, max_vacant + 1), len(present))
        js = rng.choice(present, size=n_to_perturb, replace=False)
        for j in js:
            original = query_counts[i, j]
            new_val = max(0.0, original * (1.0 - vacancy_fraction))
            query_counts[i, j] = new_val
        n_vacant[i] = n_to_perturb

    return query_counts, source_idx, n_vacant


def recover_counts_nnls_batch(
    descriptors: np.ndarray,
    emb_matrix: np.ndarray,
    n_jobs: int = 1,
) -> np.ndarray:
    """Recover count vectors from descriptors via NNLS.

    Uses scipy.optimize.nnls with increased maxiter to avoid convergence errors.
    Parallelized with joblib processes (nnls is pure Python, threads don't help).
    """
    from joblib import Parallel, delayed

    n = descriptors.shape[0]
    n_elem = emb_matrix.shape[0]
    E_T = emb_matrix.T
    max_iter = max(3 * n_elem, 10000)

    if n_jobs <= 1:
        recovered = np.zeros((n, n_elem), dtype=np.float64)
        for i in range(n):
            recovered[i], _ = nnls(E_T, descriptors[i], maxiter=max_iter)
        return recovered

    def _solve_batch(indices):
        out = np.zeros((len(indices), n_elem), dtype=np.float64)
        for j, i in enumerate(indices):
            out[j], _ = nnls(E_T, descriptors[i], maxiter=max_iter)
        return out

    batch_size = max(1, n // (n_jobs * 4))
    batches = [list(range(i, min(i + batch_size, n)))
               for i in range(0, n, batch_size)]

    results = Parallel(n_jobs=n_jobs, prefer="processes")(
        delayed(_solve_batch)(batch) for batch in batches
    )
    return np.concatenate(results)


def compute_formula_types(counts: np.ndarray) -> np.ndarray:
    """Classify compositions as binary/ternary/quaternary/pentanary/senary/other."""
    n_elems = (counts > 0).sum(axis=1)
    type_map = {2: "binary", 3: "ternary", 4: "quaternary", 5: "pentanary", 6: "senary"}
    return np.array([type_map.get(n, "other") for n in n_elems])


def compute_metrics(
    true_counts: np.ndarray,
    rec_counts: np.ndarray,
    formula_types: np.ndarray | None = None,
) -> dict:
    """Compute recovery metrics."""
    errors = np.max(np.abs(true_counts - rec_counts), axis=1)
    exact = float(np.mean(errors < 0.5))
    result = {
        "exact_recovery_rate": exact,
        "mean_max_abs_error": float(np.mean(errors)),
        "median_max_abs_error": float(np.median(errors)),
        "mse": float(np.mean((true_counts - rec_counts) ** 2)),
    }
    if formula_types is not None:
        for ft in ["binary", "ternary", "quaternary", "pentanary", "senary"]:
            mask = formula_types == ft
            if mask.sum() > 0:
                result[f"{ft}_exact_rate"] = float(np.mean(errors[mask] < 0.5))
                result[f"{ft}_mean_err"] = float(np.mean(errors[mask]))
                result[f"{ft}_n"] = int(mask.sum())
            else:
                result[f"{ft}_exact_rate"] = np.nan
                result[f"{ft}_mean_err"] = np.nan
                result[f"{ft}_n"] = 0
    return result


def main():
    parser = argparse.ArgumentParser(description="E5 Task 4: vacancy/disorder composition recovery")
    parser.add_argument("--n-queries", type=int, default=50000)
    parser.add_argument("--n-ref", type=int, default=100_000)
    parser.add_argument("--vacancy-fractions", type=str,
                        default="0.05,0.10,0.15,0.20,0.25,0.30,0.50")
    parser.add_argument("--max-vacant", type=int, default=3,
                        help="Max number of elements to perturb per composition")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-dir", type=str, default="results")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Alias for --checkpoint-dir")
    parser.add_argument("--real-path", type=str, default=None)
    parser.add_argument("--coherence-dir", type=str, default=None,
                        help="Directory with coherence projection npz files from task3d")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--n-jobs", type=int, default=1,
                        help="Number of parallel workers for NNLS")
    args = parser.parse_args()

    if args.output_dir:
        args.checkpoint_dir = args.output_dir

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    csv_path = ckpt_dir / "task4_results.csv"

    vacancy_fracs = [float(x) for x in args.vacancy_fractions.split(",")]

    # Coherence projections directory
    if args.coherence_dir:
        coherence_dir = Path(args.coherence_dir)
    else:
        coherence_dir = _HERE.parent / "task3_composition_injectivity" / "results"

    done: set = set()
    if args.resume and csv_path.exists():
        existing = pd.read_csv(csv_path)
        if "max_vacant" not in existing.columns:
            logger.info("Old CSV format detected (no max_vacant column), starting fresh")
        elif "n_queries" in existing.columns and len(existing) > 0 and existing["n_queries"].iloc[0] != args.n_queries:
            logger.info(f"n_queries changed ({existing['n_queries'].iloc[0]} → {args.n_queries}), starting fresh")
        else:
            done = set(zip(
                existing["embedding"], existing["method"],
                existing["dim"].astype(str), existing["vacancy_fraction"].astype(str),
                existing["max_vacant"].astype(str)
            ))
            logger.info(f"Resuming: {len(done)} configs done")

    # Load reference compositions
    if args.real_path:
        real_path = Path(args.real_path)
    else:
        real_path = _HERE.parent / "task3_composition_injectivity" / "results" / "real_compositions.npz"
    logger.info(f"Loading reference compositions from {real_path} ...")
    data = np.load(real_path, allow_pickle=True)
    ref_counts = data["count_vectors"]
    if len(ref_counts) > args.n_ref:
        idx = np.random.default_rng(args.seed).choice(len(ref_counts), args.n_ref, replace=False)
        ref_counts = ref_counts[idx]
    logger.info(f"  Reference pool: {len(ref_counts)} compositions")

    # Pre-compute formula types for the reference pool
    ref_ftypes = compute_formula_types(ref_counts)
    logger.info(f"  Formula type breakdown: " +
                ", ".join(f"{ft}={np.sum(ref_ftypes == ft)}"
                           for ft in ["binary", "ternary", "quaternary", "pentanary", "senary"]))

    rng = np.random.default_rng(args.seed)
    results = []
    t_start = time.time()

    for emb_type in EMBEDDING_TYPES:
        for method in COMPRESSION_METHODS:
            # Determine dims for this method
            if method == "full":
                dims = [None]
            elif method == "coherence":
                dims = COHERENCE_DIMS
            else:
                dims = COMPRESS_DIMS

            for dim in dims:
                if method == "full" and dim is not None:
                    continue
                if method != "full" and dim is None:
                    continue

                # Load embedding matrix
                try:
                    emb_matrix, dim_label = load_for_grid(
                        emb_type, method, dim, coherence_dir=coherence_dir,
                    )
                    actual_dim = emb_matrix.shape[1]
                except Exception as e:
                    logger.error(f"Failed to load {emb_type}/{method}/{dim}: {e}")
                    continue

                for vf in vacancy_fracs:
                    key = (emb_type, method, str(dim), str(vf), str(args.max_vacant))
                    if key in done:
                        continue

                    t0 = time.time()
                    logger.info(
                        f"  {emb_type}/{dim_label} vf={vf:.2f} "
                        f"max_vacant={args.max_vacant} (dim={actual_dim}) ..."
                    )

                    # Generate vacancy-perturbed queries
                    query_counts, source_idx, n_vacant = generate_vacancy_queries(
                        ref_counts, args.n_queries, vf, rng,
                        max_vacant=args.max_vacant,
                    )

                    # Embed perturbed compositions
                    query_desc = query_counts @ emb_matrix

                    # Recover perturbed counts via NNLS
                    rec_counts = recover_counts_nnls_batch(
                        query_desc, emb_matrix, n_jobs=args.n_jobs,
                    )

                    # Compute metrics against the *perturbed* counts
                    query_ftypes = ref_ftypes[source_idx]
                    metrics = compute_metrics(query_counts, rec_counts, query_ftypes)

                    row = {
                        "embedding": emb_type,
                        "method": method,
                        "dim": str(dim),
                        "actual_dim": actual_dim,
                        "vacancy_fraction": vf,
                        "max_vacant": args.max_vacant,
                        "n_queries": args.n_queries,
                        "n_ref": len(ref_counts),
                        "mean_n_vacant": float(np.mean(n_vacant)),
                        **metrics,
                        "time_s": time.time() - t0,
                    }
                    results.append(row)
                    logger.info(
                        f"    exact={metrics['exact_recovery_rate']:.4f} "
                        f"mean_err={metrics['mean_max_abs_error']:.4f} "
                        f"({time.time()-t0:.1f}s)"
                    )

                    # Append new rows to existing CSV (preserves resumed data)
                    if csv_path.exists():
                        old_df = pd.read_csv(csv_path)
                        pd.concat([old_df, pd.DataFrame(results)], ignore_index=True).to_csv(csv_path, index=False)
                    else:
                        pd.DataFrame(results).to_csv(csv_path, index=False)
                    results = []  # clear to avoid re-writing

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
    logger.info(f"Total configs: {len(df)}")
    logger.info(f"Total time: {(time.time() - t_start)/60:.1f} min")
    logger.info(f"Results: {csv_path}")


if __name__ == "__main__":
    main()

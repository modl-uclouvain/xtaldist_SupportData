#!/usr/bin/env python3
"""
E5 Task 2: Density-atom-count relation.

For each of 70000 structures (10000 per crystal system), compute:
  - crystal AMD (geometric, w_chem=0) up to k_max
  - lattice AMD (primitive, supercell-safe) up to k_max
  - volume-based n estimate: V_cell / V_prim_lattice (exact, k-independent)
  - cumsum ratio: [sum(AMD_lat[1..k]) / sum(AMD[1..k])]^3 at k_max
  - extrapolation: fit n + A/k to cumsum ratio tail checkpoints

The cumulative-sum ratio is smoother than the raw ratio (AMD_lat/AMD)^3
because summation averages out shell-crossing oscillations.

Usage:
    python run_task2.py [--n-per-system 10000] [--k-max 200] [--seed 42]
                        [--checkpoint-dir results/] [--resume]
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import curve_fit

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent.parent.parent / "xtaldist-dev" / "src"
sys.path.insert(0, str(_SRC))
sys.path.insert(0, str(_HERE.parent.parent))

from xtaldist.lattice import primitive_lattice, lattice_amd  # noqa: E402
from xtaldist.amd import compute_amd  # noqa: E402
from xtaldist.augmented import build_augmented  # noqa: E402
from xtaldist.embeddings import Embedding, load_embeddings  # noqa: E402
from xtaldist.io import structure_site_embeddings  # noqa: E402

from common.data_loading import (  # noqa: E402
    load_metadata,
    stratified_sample_by_crystal_system,
    load_selected_structures,
    row_to_structure,
)

logger = logging.getLogger("task2")

# Module-level global for embeddings — inherited by forked workers
_EMB_DICT = None


def _get_emb_dict():
    global _EMB_DICT
    if _EMB_DICT is None:
        _EMB_DICT = load_embeddings(Embedding.MATTERVIAL)
    return _EMB_DICT


def process_one(row, k_max: int) -> dict:
    """Process a single structure for density-atom-count relation."""
    t0 = time.time()
    mid = row["material_id"]
    try:
        struct = row_to_structure(row)
        cell = np.array(struct.lattice.matrix, dtype=float)
        frac = np.array(struct.frac_coords, dtype=float)
        species = [str(s) for s in struct.species]
        n_atoms = len(species)

        emb_dict = _get_emb_dict()
        site_emb = structure_site_embeddings(struct, emb_dict)
        aug_geom = build_augmented(struct.cart_coords, site_emb, 0.0)
        amd_crystal = compute_amd(struct, aug_geom, k_max, w_chem=0.0)

        prim = primitive_lattice(cell, frac, species)
        amd_lat = lattice_amd(prim, k=k_max)

        vol_cell = abs(np.linalg.det(cell))
        vol_prim = abs(np.linalg.det(prim))
        multiplicity = vol_cell / max(vol_prim, 1e-12)
        n_true_prim = n_atoms / max(multiplicity, 1e-12)

        k_checkpoints = [5, 10, 20, 50, 100, 200]
        k_checkpoints = [k for k in k_checkpoints if k <= k_max]
        ratio_at_k = {}
        for k in k_checkpoints:
            r = (amd_lat[k - 1] / max(amd_crystal[k - 1], 1e-12)) ** 3
            ratio_at_k[f"ratio_k{k}"] = float(r)

        safe_crystal = np.maximum(amd_crystal, 1e-12)
        cum_lat = np.cumsum(amd_lat)
        cum_cry = np.cumsum(safe_crystal)
        cumsum_ratio = (cum_lat / cum_cry) ** 3

        # Primary estimator: cumsum ratio at k_max
        n_estimated = float(cumsum_ratio[k_max - 1])
        n_amd_error = abs(n_estimated - n_true_prim) / max(n_true_prim, 1e-12)

        # Secondary: extrapolation fit n + A/k on tail checkpoints
        tail_ks = [k for k in k_checkpoints if k >= 50]
        n_est_extrap = np.nan
        if len(tail_ks) >= 2:
            tail_vals = [float(cumsum_ratio[k - 1]) for k in tail_ks]
            def _model(k, n, A): return n + A / k
            try:
                popt, _ = curve_fit(_model, np.array(tail_ks, dtype=float),
                                    np.array(tail_vals), p0=[tail_vals[-1], 1.0],
                                    maxfev=5000)
                n_est_extrap = float(popt[0])
            except Exception:
                pass

        # Also compute cumsum at each checkpoint for diagnostics
        cumsum_at_k = {}
        for k in k_checkpoints:
            cumsum_at_k[f"cumsum_k{k}"] = float(cumsum_ratio[k - 1])

        n_extrap_error = abs(n_est_extrap - n_true_prim) / max(n_true_prim, 1e-12) \
            if np.isfinite(n_est_extrap) else np.nan

        row_out = {
            "material_id": mid,
            "crystal_system": row["crystal_system"],
            "sg_number": row["sg_number"],
            "n_atoms_conv": n_atoms,
            "multiplicity": multiplicity,
            "n_true_prim": n_true_prim,
            "n_estimated_amd": n_estimated,
            "n_amd_error": n_amd_error,
            "n_estimated_extrap": n_est_extrap,
            "n_extrap_error": n_extrap_error,
            "time_s": time.time() - t0,
        }
        row_out.update(ratio_at_k)
        row_out.update(cumsum_at_k)
        return row_out

    except Exception as e:
        logger.error(f"Failed on {mid}: {e}")
        return {
            "material_id": mid,
            "crystal_system": row["crystal_system"],
            "sg_number": row["sg_number"],
            "n_atoms_conv": len(row["atomic_numbers"]),
            "multiplicity": np.nan,
            "n_true_prim": np.nan,
            "n_estimated_amd": np.nan,
            "n_amd_error": np.nan,
            "n_estimated_extrap": np.nan,
            "n_extrap_error": np.nan,
            "time_s": time.time() - t0,
        }


def main():
    parser = argparse.ArgumentParser(description="E5 Task 2: density-atom-count relation")
    parser.add_argument("--n-per-system", type=int, default=100)
    parser.add_argument("--k-max", type=int, default=200, help="Maximum AMD shells to compute")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-dir", type=str, default="results")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--n-jobs", type=int, default=1, help="Number of parallel workers")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    csv_path = ckpt_dir / "task2_results.csv"

    done_ids: set[str] = set()
    if args.resume and csv_path.exists():
        existing = pd.read_csv(csv_path)
        done_ids = set(existing["material_id"].values)
        logger.info(f"Resuming: {len(done_ids)} structures already processed")

    logger.info("Loading metadata ...")
    meta = load_metadata()
    sample = stratified_sample_by_crystal_system(meta, n_per_system=args.n_per_system, seed=args.seed)
    logger.info(f"Sampled {len(sample)} structures")

    heavy = load_selected_structures(sample)
    logger.info(f"Loaded {len(heavy)} structures with coordinates")

    # Load embeddings before parallelizing (inherited by forked workers)
    _get_emb_dict()
    logger.info("Loaded embeddings")

    t_start = time.time()
    todo = [row.to_dict() for _, row in heavy.iterrows() if row["material_id"] not in done_ids]
    logger.info(f"Processing {len(todo)} structures with {args.n_jobs} workers")

    batch_size = max(args.n_jobs * 2, 32)
    all_results = []

    for batch_start in range(0, len(todo), batch_size):
        batch = todo[batch_start:batch_start + batch_size]
        batch_results = Parallel(n_jobs=args.n_jobs, backend="loky", timeout=300)(
            delayed(process_one)(row, args.k_max)
            for row in batch
        )
        all_results.extend(batch_results)

        pd.DataFrame(all_results).to_csv(csv_path, index=False)
        elapsed = time.time() - t_start
        n_done = len(done_ids) + len(all_results)
        last = batch_results[-1]
        logger.info(f"  [{n_done}/{len(heavy)}] {last['material_id']} | n_prim={last.get('n_true_prim', float('nan')):.2f} n_amd={last.get('n_estimated_amd', float('nan')):.2f} | {elapsed:.0f}s")

    df = pd.DataFrame(all_results)
    if not df.empty and args.resume and csv_path.exists():
        df = pd.read_csv(csv_path)
    elif df.empty and csv_path.exists():
        df = pd.read_csv(csv_path)

    if not df.empty:
        logger.info("=" * 60)
        logger.info(f"Total structures: {len(df)}")
        logger.info(f"Mean n_amd_error: {df['n_amd_error'].mean():.4f}")
        logger.info(f"Median n_amd_error: {df['n_amd_error'].median():.4f}")
        logger.info(f"Failures (NaN): {df['n_amd_error'].isna().sum()}")
        # Show convergence at key k values
        for k_col in [c for c in df.columns if c.startswith('ratio_k') or c.startswith('cumsum_k')]:
            vals = df[k_col].dropna()
            if len(vals) > 0:
                logger.info(f"  {k_col}: mean={vals.mean():.3f} std={vals.std():.3f}")
        if 'n_extrap_error' in df.columns:
            valid = df['n_extrap_error'].dropna()
            if len(valid) > 0:
                logger.info(f"Extrapolation error: mean={valid.mean():.4f} median={valid.median():.4f}")
        logger.info(f"Total time: {(time.time() - t_start)/60:.1f} min")
        for cs in df["crystal_system"].unique():
            sub = df[df["crystal_system"] == cs]
            logger.info(f"  {cs:15s}: n={len(sub):3d}  amd_err={sub['n_amd_error'].mean():.4f}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Progressive k-escalation for Task 2 failures.

Takes the 334 structures that failed rounding at k=200 (cumsum estimator),
and progressively increases k: 500, 600, 700, ..., 2000. At each step,
checks how many structures now round correctly with the cumsum ratio.

Output: results_cumsum_k200/exceptions_resolution.csv

Usage:
    python run_task2_exceptions.py [--n-jobs 64] [--k-start 500] [--k-end 2000] [--k-step 100]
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
    load_selected_structures,
    row_to_structure,
)

logger = logging.getLogger("task2_exceptions")

_EMB_DICT = None


def _get_emb_dict():
    global _EMB_DICT
    if _EMB_DICT is None:
        _EMB_DICT = load_embeddings(Embedding.MATTERVIAL)
    return _EMB_DICT


def process_one(row, k_max: int) -> dict:
    """Compute cumsum ratio at k_max for one structure."""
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

        safe_crystal = np.maximum(amd_crystal, 1e-12)
        cum_lat = np.cumsum(amd_lat)
        cum_cry = np.cumsum(safe_crystal)
        cumsum_ratio = (cum_lat / cum_cry) ** 3

        n_est = float(cumsum_ratio[k_max - 1])

        # Also save cumsum at intermediate k for trajectory analysis
        result = {
            "material_id": mid,
            "crystal_system": row["crystal_system"],
            "sg_number": row["sg_number"],
            "n_true_prim": n_true_prim,
            "n_estimated": n_est,
            "n_rounded": round(n_est),
            "correct": round(n_est) == round(n_true_prim),
            "error": abs(n_est - n_true_prim) / max(n_true_prim, 1e-12),
            "time_s": time.time() - t0,
        }

        for k in [100, 200, 300, 500, 750, 1000, 1500, 2000]:
            if k <= k_max:
                result[f"cumsum_k{k}"] = float(cumsum_ratio[k - 1])

        return result

    except Exception as e:
        logger.error(f"Failed on {mid}: {e}")
        return {
            "material_id": mid,
            "crystal_system": row["crystal_system"],
            "sg_number": row["sg_number"],
            "n_true_prim": np.nan,
            "n_estimated": np.nan,
            "n_rounded": np.nan,
            "correct": False,
            "error": np.nan,
            "time_s": time.time() - t0,
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k-start", type=int, default=500)
    parser.add_argument("--k-end", type=int, default=2000)
    parser.add_argument("--k-step", type=int, default=100)
    parser.add_argument("--n-jobs", type=int, default=64)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    # Load failures from the k=200 run
    results_dir = _HERE / "results_cumsum_k200"
    df = pd.read_csv(results_dir / "task2_results.csv")
    nr = df.n_estimated_amd.round()
    failures = df[nr != df.n_true_prim].copy()
    fail_ids = set(failures.material_id)
    logger.info(f"Loaded {len(failures)} failures from k=200 run")

    # Load structure data
    meta = load_metadata()
    selected = meta[meta.material_id.isin(fail_ids)].copy()
    heavy = load_selected_structures(selected)
    logger.info(f"Loaded {len(heavy)} structures with coordinates")

    _get_emb_dict()

    # Progressive k escalation
    k_values = list(range(args.k_start, args.k_end + 1, args.k_step))
    all_results = {}  # k -> DataFrame

    # Track which structures are still unresolved
    remaining_ids = fail_ids.copy()

    for k in k_values:
        if not remaining_ids:
            logger.info(f"All structures resolved before k={k}. Stopping.")
            break

        # Filter to only unresolved structures
        todo_rows = heavy[heavy.material_id.isin(remaining_ids)]
        todo = [row.to_dict() for _, row in todo_rows.iterrows()]

        logger.info(f"k={k}: processing {len(todo)} remaining structures")
        t_start = time.time()

        batch_size = max(args.n_jobs * 2, 32)
        batch_results = []
        for batch_start in range(0, len(todo), batch_size):
            batch = todo[batch_start:batch_start + batch_size]
            results = Parallel(n_jobs=args.n_jobs, backend="loky", timeout=300)(
                delayed(process_one)(row, k) for row in batch
            )
            batch_results.extend(results)

        elapsed = time.time() - t_start
        kdf = pd.DataFrame(batch_results)
        kdf["k"] = k
        all_results[k] = kdf

        # Check which are now resolved
        resolved = kdf[kdf.correct].material_id.tolist()
        n_resolved = len(resolved)
        remaining_ids -= set(resolved)

        n_total = len(fail_ids)
        n_fixed = n_total - len(remaining_ids)
        pct = 100 * n_fixed / n_total

        logger.info(
            f"k={k}: {n_resolved} resolved this step, "
            f"{n_fixed}/{n_total} total ({pct:.1f}%), "
            f"{len(remaining_ids)} remaining, {elapsed:.0f}s"
        )

    # Combine all results
    if all_results:
        combined = pd.concat(all_results.values(), ignore_index=True)
        out_path = results_dir / "exceptions_resolution.csv"
        combined.to_csv(out_path, index=False)
        logger.info(f"Saved {len(combined)} results to {out_path}")

    # Final summary
    n_total = len(fail_ids)
    n_fixed = n_total - len(remaining_ids)
    logger.info("=" * 60)
    logger.info(f"FINAL: {n_fixed}/{n_total} resolved ({100*n_fixed/n_total:.1f}%)")
    logger.info(f"Remaining unresolved: {len(remaining_ids)}")
    if remaining_ids:
        # Show the unresolved structures
        last_k = max(all_results.keys())
        last_df = all_results[last_k]
        unresolved = last_df[last_df.material_id.isin(remaining_ids)]
        logger.info(f"\nUnresolved at k={last_k}:")
        for _, row in unresolved.iterrows():
            logger.info(
                f"  {row.material_id:25s} n={row.n_true_prim:3.0f} "
                f"est={row.n_estimated:8.3f} err={row.error:.4f} "
                f"cs={row.crystal_system}"
            )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Test alternative n-estimation methods on a 503-structure subset
(203 failures + 300 random successes from the k=1000 run).

Uses k_max=500. Computes full AMD arrays, then applies multiple
estimators to the ratio (AMD_lat(k)/AMD(k))^3:

  1. mean_window      - mean of ratio over [251,500] (baseline, k_max=500 equiv.)
  2. median_window    - median of ratio over [251,500]
  3. trimmed_mean_10  - 10% trimmed mean over [251,500]
  4. trimmed_mean_20  - 20% trimmed mean over [251,500]
  5. cumsum_ratio     - [sum(AMD_lat[1..k]) / sum(AMD[1..k])]^3, evaluated at k=500
  6. cumsum_mean      - mean of cumsum_ratio over k in [251,500]
  7. cumsum_median    - median of cumsum_ratio over k in [251,500]
  8. adaptive_window  - mean over [k_stable,500] where k_stable is found by
                         detecting where the running std drops below 5% of the mean
  9. single_k500      - ratio at k=500 (reference)

Usage:
    python test_n_estimators.py [--n-jobs 64] [--k-max 500]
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

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent.parent.parent / "xtaldist-dev" / "src"
sys.path.insert(0, str(_SRC))
sys.path.insert(0, str(_HERE.parent.parent))

from xtaldist.lattice import primitive_lattice, lattice_amd
from xtaldist.amd import compute_amd
from xtaldist.augmented import build_augmented
from xtaldist.embeddings import Embedding, load_embeddings
from xtaldist.io import structure_site_embeddings

from common.data_loading import (
    load_metadata,
    load_selected_structures,
    row_to_structure,
)

logger = logging.getLogger("test_n_estimators")

_EMB_DICT = None


def _get_emb_dict():
    global _EMB_DICT
    if _EMB_DICT is None:
        _EMB_DICT = load_embeddings(Embedding.MATTERVIAL)
    return _EMB_DICT


def trimmed_mean(a: np.ndarray, fraction: float) -> float:
    """Mean after removing top and bottom `fraction` of values."""
    n = len(a)
    k = int(n * fraction)
    if k == 0:
        return float(np.mean(a))
    s = np.sort(a)
    return float(np.mean(s[k:-k]))


def process_one(row, k_max: int) -> dict:
    """Compute AMDs and all n-estimators for one structure."""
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

        # Full ratio array: ratio[k] = (amd_lat[k] / amd_crystal[k])^3 for k=1..k_max
        safe_crystal = np.maximum(amd_crystal, 1e-12)
        ratio_full = (amd_lat / safe_crystal) ** 3

        # Window: upper half [k_half, k_max)
        k_half = k_max // 2
        window = ratio_full[k_half:]

        # Cumulative sum ratio: [sum(amd_lat[0..k]) / sum(amd_crystal[0..k])]^3
        cum_lat = np.cumsum(amd_lat)
        cum_cry = np.cumsum(safe_crystal)
        cumsum_ratio = (cum_lat / cum_cry) ** 3
        cumsum_window = cumsum_ratio[k_half:]

        # Adaptive window: find k where running std of ratio over last 50 values
        # drops below 10% of running mean
        adaptive_start = k_half
        run_window = 50
        if k_max > k_half + run_window:
            for k in range(k_half, k_max - run_window):
                seg = ratio_full[k:k + run_window]
                seg_mean = np.mean(seg)
                seg_std = np.std(seg)
                if seg_mean > 0 and seg_std / seg_mean < 0.05:
                    adaptive_start = k
                    break

        result = {
            "material_id": mid,
            "crystal_system": row["crystal_system"],
            "sg_number": row["sg_number"],
            "n_true_prim": n_true_prim,
            # Estimators
            "single_k500": float(ratio_full[k_max - 1]),
            "mean_window": float(np.mean(window)),
            "median_window": float(np.median(window)),
            "trimmed_mean_10": trimmed_mean(window, 0.10),
            "trimmed_mean_20": trimmed_mean(window, 0.20),
            "cumsum_k500": float(cumsum_ratio[k_max - 1]),
            "cumsum_mean": float(np.mean(cumsum_window)),
            "cumsum_median": float(np.median(cumsum_window)),
            "adaptive_mean": float(np.mean(ratio_full[adaptive_start:])),
            "adaptive_start": int(adaptive_start),
            "time_s": time.time() - t0,
        }

        # Also save ratio at a few k values for diagnostics
        for k in [5, 10, 20, 50, 100, 200, 300, 400, 500, 600, 750, 1000]:
            if k <= k_max:
                result[f"ratio_k{k}"] = float(ratio_full[k - 1])
                result[f"cumsum_k{k}"] = float(cumsum_ratio[k - 1])

        return result

    except Exception as e:
        logger.error(f"Failed on {mid}: {e}")
        return {
            "material_id": mid,
            "crystal_system": row["crystal_system"],
            "n_true_prim": np.nan,
            "single_k500": np.nan,
            "mean_window": np.nan,
            "median_window": np.nan,
            "trimmed_mean_10": np.nan,
            "trimmed_mean_20": np.nan,
            "cumsum_k500": np.nan,
            "cumsum_mean": np.nan,
            "cumsum_median": np.nan,
            "adaptive_mean": np.nan,
            "adaptive_start": -1,
            "time_s": time.time() - t0,
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k-max", type=int, default=500)
    parser.add_argument("--n-jobs", type=int, default=64)
    parser.add_argument("--checkpoint-dir", type=str, default="results")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    # Load the original results to identify failures and select subset
    orig = pd.read_csv(_HERE / "results" / "task2_results.csv")
    nr = orig.n_estimated_amd.round()
    failures = orig[nr != orig.n_true_prim]
    successes = orig[nr == orig.n_true_prim].sample(300, random_state=42)
    subset = pd.concat([failures, successes]).sort_index()
    subset_ids = set(subset["material_id"].values)
    logger.info(f"Subset: {len(subset)} structures ({len(failures)} failures + {len(successes)} successes)")

    # Load metadata and find our subset structures
    meta = load_metadata()
    selected = meta[meta["material_id"].isin(subset_ids)].copy()
    logger.info(f"Found {len(selected)} structures in metadata")

    heavy = load_selected_structures(selected)
    logger.info(f"Loaded {len(heavy)} structures with coordinates")

    _get_emb_dict()
    logger.info("Loaded embeddings")

    t_start = time.time()
    todo = [row.to_dict() for _, row in heavy.iterrows()]

    batch_size = max(args.n_jobs * 2, 32)
    all_results = []

    for batch_start in range(0, len(todo), batch_size):
        batch = todo[batch_start:batch_start + batch_size]
        batch_results = Parallel(n_jobs=args.n_jobs, backend="loky", timeout=300)(
            delayed(process_one)(row, args.k_max)
            for row in batch
        )
        all_results.extend(batch_results)
        n_done = len(all_results)
        last = batch_results[-1]
        logger.info(
            f"  [{n_done}/{len(todo)}] {last['material_id']} "
            f"| n_true={last.get('n_true_prim', float('nan')):.1f} "
            f"| {time.time() - t_start:.0f}s"
        )

    df = pd.DataFrame(all_results)
    out_path = Path(args.checkpoint_dir) / "test_n_estimators.csv"
    df.to_csv(out_path, index=False)
    logger.info(f"Saved {len(df)} results to {out_path}")

    # Summary
    estimators = [
        "single_k500", "mean_window", "median_window",
        "trimmed_mean_10", "trimmed_mean_20",
        "cumsum_k500", "cumsum_mean", "cumsum_median",
        "adaptive_mean",
    ]

    logger.info("=" * 70)
    logger.info(f"{'Estimator':<25s} {'Correct':>8s} {'%':>7s} {'MeanErr':>8s} {'MedErr':>8s}")
    logger.info("-" * 70)

    is_failure = subset.set_index("material_id").loc[df.material_id].index.isin(failures.material_id)
    df["was_failure"] = is_failure

    for est in estimators:
        vals = df[est].dropna()
        rounded = vals.round()
        true = df.loc[vals.index, "n_true_prim"]
        correct = (rounded == true).sum()
        err = ((vals - true).abs() / true)
        logger.info(
            f"{est:<25s} {correct:>5d}/{len(df)} "
            f"{100 * correct / len(df):>6.2f}% "
            f"{err.mean():>8.4f} {err.median():>8.4f}"
        )

    logger.info("")
    logger.info("On 203 known failures only:")
    fail_df = df[df["was_failure"]]
    for est in estimators:
        vals = fail_df[est].dropna()
        rounded = vals.round()
        true = fail_df.loc[vals.index, "n_true_prim"]
        correct = (rounded == true).sum()
        logger.info(f"  {est:<25s} {correct:>3d}/{len(fail_df)}")

    logger.info(f"Total time: {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()

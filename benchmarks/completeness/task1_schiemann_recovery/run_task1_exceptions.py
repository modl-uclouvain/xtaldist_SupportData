#!/usr/bin/env python3
"""
E5 Task 1 — Exceptions: targeted recovery of the 7 failing structures.

For each failing structure, tries a cascade of increasingly aggressive
recovery strategies and reports the best result.

Usage:
    python run_task1_exceptions.py
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent.parent.parent / "xtaldist-dev" / "src"
sys.path.insert(0, str(_SRC))
sys.path.insert(0, str(_HERE.parent.parent))

from xtaldist.lattice import (
    primitive_lattice, lattice_amd, recover_lattice,
    InsufficientSpectrumError,
)
from common.data_loading import (
    load_metadata, load_selected_structures, row_to_structure,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("task1_exceptions")

# The 7 failing material IDs from the 70k run (job 14937684)
FAIL_IDS = [
    "alex<agm002078358>",
    "alex<agm002346173>",
    "alex<agm003452760>",
    "alex<agm005156176>",
    "alex<agm003624604>",
    "alex<agm003316213>",
    "alex<agm003289885>",
]


def niggli_reduce(cell: np.ndarray) -> np.ndarray:
    from pymatgen.core import Lattice
    return np.array(Lattice(cell).get_niggli_reduced_lattice().matrix)


def cell_to_params(cell: np.ndarray) -> np.ndarray:
    a = np.linalg.norm(cell[0])
    b = np.linalg.norm(cell[1])
    c = np.linalg.norm(cell[2])
    alpha = np.degrees(np.arccos(np.clip(np.dot(cell[1], cell[2]) / (b * c), -1, 1)))
    beta = np.degrees(np.arccos(np.clip(np.dot(cell[0], cell[2]) / (a * c), -1, 1)))
    gamma = np.degrees(np.arccos(np.clip(np.dot(cell[0], cell[1]) / (a * b), -1, 1)))
    return np.array([a, b, c, alpha, beta, gamma])


def max_rel_error(true_params, rec_params):
    denom = np.maximum(np.abs(true_params), 1e-10)
    return float(np.max(np.abs(true_params - rec_params) / denom))


# Recovery strategies, ordered from fastest to most aggressive.
# Each returns (rec_cell, residual, label).
STRATEGIES = [
    dict(label="baseline",         n_random=40,  max_comb_seeds=200,  k_loss=50,  time_budget=15),
    dict(label="retry_standard",   n_random=200, max_comb_seeds=1000, k_loss=100, time_budget=30),
    dict(label="retry_k200",       n_random=200, max_comb_seeds=1000, k_loss=200, time_budget=30),
    dict(label="retry_k400",       n_random=200, max_comb_seeds=1000, k_loss=400, time_budget=30),
    dict(label="aggressive",       n_random=500, max_comb_seeds=2000, k_loss=100, time_budget=60),
    dict(label="aggressive_k200",  n_random=500, max_comb_seeds=2000, k_loss=200, time_budget=60),
    dict(label="aggressive_k400",  n_random=500, max_comb_seeds=2000, k_loss=400, time_budget=60),
    dict(label="maximal",          n_random=1000,max_comb_seeds=5000, k_loss=100, time_budget=120),
    dict(label="maximal_k200",     n_random=1000,max_comb_seeds=5000, k_loss=200, time_budget=120),
    dict(label="maximal_k400",     n_random=1000,max_comb_seeds=5000, k_loss=400, time_budget=120),
]


def try_strategy(amd_lat, n_shell, strategy):
    """Attempt recovery with a single strategy. Returns (cell, residual, label) or None."""
    try:
        rec_cell, residual = recover_lattice(
            amd_lat,
            n_shell=n_shell,
            n_random=strategy["n_random"],
            seed=0,
            max_comb_seeds=strategy["max_comb_seeds"],
            time_budget=strategy["time_budget"],
            k_loss=strategy["k_loss"],
        )
        return (rec_cell, residual, strategy["label"])
    except InsufficientSpectrumError:
        return None
    except Exception as e:
        logger.warning(f"  {strategy['label']}: error {type(e).__name__}: {e}")
        return None


def process_exception(row, n_shell=4, k_seed=400):
    mid = row["material_id"]
    t0 = time.time()

    struct = row_to_structure(row)
    cell = np.array(struct.lattice.matrix, dtype=float)
    frac = np.array(struct.frac_coords, dtype=float)
    species = [str(s) for s in struct.species]

    true_prim = primitive_lattice(cell, frac, species)
    amd_lat = lattice_amd(true_prim, k=k_seed)

    true_niggli = niggli_reduce(true_prim)
    true_params = cell_to_params(true_niggli)
    aniso_ratio = float(max(true_params[:3]) / min(true_params[:3]))

    logger.info(f"{'='*60}")
    logger.info(f"{mid} | cs={row['crystal_system']} sg={row['sg_number']} | aniso={aniso_ratio:.1f}")
    logger.info(f"  true a,b,c={true_params[:3]}  angles={true_params[3:]}")

    best = None  # (cell, residual, label, time_s)
    for strategy in STRATEGIES:
        t_strat = time.time()
        result = try_strategy(amd_lat, n_shell, strategy)
        elapsed = time.time() - t_strat
        if result is not None:
            rec_cell, residual, label = result
            rec_niggli = niggli_reduce(rec_cell)
            rec_params = cell_to_params(rec_niggli)
            niggli_err = max_rel_error(true_params, rec_params)
            logger.info(
                f"  {label:20s}: residual={residual:.2e}  "
                f"niggli_err={niggli_err:.2e}  "
                f"rec a,b,c={rec_params[:3]}  time={elapsed:.1f}s"
            )
            if best is None or residual < best[1]:
                best = (rec_cell, residual, label, elapsed, rec_params, niggli_err)
            if residual < 1e-6:
                logger.info(f"  -> converged with {label}")
                break
        else:
            logger.info(f"  {label:20s}: no seeds / error  time={elapsed:.1f}s")

    total = time.time() - t0
    if best is not None:
        rec_cell, residual, label, _, rec_params, niggli_err = best
        logger.info(f"  BEST: {label} residual={residual:.2e} niggli_err={niggli_err:.2e} total={total:.1f}s")
        return {
            "material_id": mid,
            "crystal_system": row["crystal_system"],
            "sg_number": row["sg_number"],
            "n_atoms": len(species),
            "anisotropy_ratio": aniso_ratio,
            "best_strategy": label,
            "residual": float(residual),
            "niggli_error": niggli_err,
            "true_a": true_params[0], "true_b": true_params[1], "true_c": true_params[2],
            "true_alpha": true_params[3], "true_beta": true_params[4], "true_gamma": true_params[5],
            "rec_a": rec_params[0], "rec_b": rec_params[1], "rec_c": rec_params[2],
            "rec_alpha": rec_params[3], "rec_beta": rec_params[4], "rec_gamma": rec_params[5],
            "time_s": total,
        }
    else:
        logger.warning(f"  ALL STRATEGIES FAILED for {mid}")
        return {
            "material_id": mid,
            "crystal_system": row["crystal_system"],
            "sg_number": row["sg_number"],
            "n_atoms": len(species),
            "anisotropy_ratio": aniso_ratio,
            "best_strategy": "none",
            "residual": np.nan,
            "niggli_error": np.nan,
            "true_a": true_params[0], "true_b": true_params[1], "true_c": true_params[2],
            "true_alpha": true_params[3], "true_beta": true_params[4], "true_gamma": true_params[5],
            "rec_a": np.nan, "rec_b": np.nan, "rec_c": np.nan,
            "rec_alpha": np.nan, "rec_beta": np.nan, "rec_gamma": np.nan,
            "time_s": total,
        }


def main():
    logger.info("Loading metadata ...")
    meta = load_metadata()
    selected = meta[meta["material_id"].isin(FAIL_IDS)].copy()
    logger.info(f"Found {len(selected)} of {len(FAIL_IDS)} failing structures in metadata")
    if len(selected) < len(FAIL_IDS):
        missing = set(FAIL_IDS) - set(selected["material_id"].values)
        logger.warning(f"Missing from metadata: {missing}")

    heavy = load_selected_structures(selected)
    logger.info(f"Loaded {len(heavy)} structures with coordinates")

    results = []
    for _, row in heavy.iterrows():
        result = process_exception(row)
        results.append(result)

    df = pd.DataFrame(results)
    out_path = _HERE / "results" / "task1_exceptions.csv"
    df.to_csv(out_path, index=False)
    logger.info(f"Saved {len(df)} results to {out_path}")

    n_recovered = (df["residual"] < 1e-2).sum()
    logger.info(f"Recovered {n_recovered}/{len(df)} exceptions")
    for _, r in df.iterrows():
        status = "OK" if r["residual"] < 1e-2 else "FAIL"
        logger.info(
            f"  {status} {r['material_id']}: "
            f"strategy={r['best_strategy']}  "
            f"residual={r['residual']:.2e}  "
            f"niggli_err={r['niggli_error']:.2e}"
        )


if __name__ == "__main__":
    main()

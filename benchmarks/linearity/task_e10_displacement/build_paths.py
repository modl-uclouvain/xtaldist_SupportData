#!/usr/bin/env python3
"""
E10' (displacement path) Tier-1 path builder: random Cartesian directions.

For every parent structure, draw M seeded random displacement directions
and sweep each over a set of dimensionless amplitude tiers f_max (fraction
of the parent's minimum interatomic distance). No structures are loaded
here -- run_e10_displacement.py loads the parent lazily per-worker and
builds the swept structures on the fly via
common.path_generators.displacement_path (which also computes d_min from
the loaded parent).

Averaging delta(x) over the M random directions gives the isotropic-average
curvature, which does not privilege any particular mode -- see
build_phonon_paths.py for the real-phonon (Tier-2) control on a subset.

Usage:
    python build_paths.py --parents-csv ../results/parents.csv \
        --output ../results/e10_displacement_paths.csv
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import sys
from pathlib import Path

import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))  # E_linearity/ for common.*

logger = logging.getLogger("e10_displacement.build_paths")

# 1e-5 is a numerical noise-floor tier (see task_e9_strain/build_paths.py).
F_TIERS = [1e-5, 0.01, 0.02, 0.05, 0.10, 0.15]
N_DIRECTIONS = 3


def _deterministic_seed(*parts: str, base_seed: int = 0) -> int:
    """Stable across processes/runs (unlike built-in hash(), which is
    randomized per-process via PYTHONHASHSEED unless disabled)."""
    h = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return base_seed + int.from_bytes(h[:4], "little") % (2**31)


def build_paths(parents: pd.DataFrame, f_tiers: list[float],
                n_directions: int, base_seed: int = 1000) -> pd.DataFrame:
    rows = []
    for _, p in parents.iterrows():
        for d_idx in range(n_directions):
            seed = _deterministic_seed(p["parent_id"], d_idx, base_seed=base_seed)
            for f_max in f_tiers:
                rows.append({
                    "path_id": f"e10d_{len(rows):06d}",
                    "task_type": "e10_displacement",
                    "parent_id": p["parent_id"],
                    "material_id": p["material_id"],
                    "split": p["split"],
                    "row_idx": p["row_idx"],
                    "sg": p["space_group"],
                    "n_atoms": p["n_atoms"],
                    "chem_class": p["chem_class"],
                    "mode": "random",
                    "seed": seed,
                    "direction_idx": d_idx,
                    "amplitude": f_max,
                })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Build E10' displacement paths (Tier 1: random)")
    parser.add_argument("--parents-csv", type=str, default="../results/parents.csv")
    parser.add_argument("--f-tiers", type=float, nargs="+", default=F_TIERS)
    parser.add_argument("--n-directions", type=int, default=N_DIRECTIONS,
                        help="Random directions per parent (averaged over at analysis time)")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--output", type=str, default="../results/e10_displacement_paths.csv")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parents = pd.read_csv(args.parents_csv)
    logger.info(f"Loaded {len(parents)} parents")

    paths = build_paths(parents, args.f_tiers, args.n_directions, args.seed)
    logger.info(f"Built {len(paths)} displacement paths "
                f"({len(parents)} parents x {args.n_directions} directions "
                f"x {len(args.f_tiers)} amplitude tiers)")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    paths.to_csv(out_path, index=False)
    logger.info(f"Saved to {out_path}")


if __name__ == "__main__":
    main()

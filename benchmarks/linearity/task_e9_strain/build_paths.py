#!/usr/bin/env python3
"""
E9' (strain path) path builder.

For every parent structure and every (mode, eps_max) combination, emit one
path row. No structures are loaded here -- run_e9_strain.py loads the
parent lazily per-worker and builds the swept structures on the fly via
common.path_generators.strain_path.

Usage:
    python build_paths.py --parents-csv ../results/parents.csv \
        --output ../results/e9_strain_paths.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))  # E_linearity/ for common.*

logger = logging.getLogger("e9_strain.build_paths")

MODES = ["hydro", "uniaxial", "shear"]
# 1e-5 is a numerical noise-floor tier: at this amplitude every delta
# should be indistinguishable from the representation's own numerical
# noise (AMD neighbor-list discontinuities, floating point). Any delta
# reported at the larger tiers must be compared against this floor.
EPS_TIERS = [1e-5, 0.005, 0.01, 0.02, 0.05, 0.10]


def build_paths(parents: pd.DataFrame, modes: list[str],
                eps_tiers: list[float]) -> pd.DataFrame:
    rows = []
    for _, p in parents.iterrows():
        for mode in modes:
            for eps in eps_tiers:
                rows.append({
                    "path_id": f"e9s_{len(rows):06d}",
                    "task_type": "e9_strain",
                    "parent_id": p["parent_id"],
                    "material_id": p["material_id"],
                    "split": p["split"],
                    "row_idx": p["row_idx"],
                    "sg": p["space_group"],
                    "n_atoms": p["n_atoms"],
                    "chem_class": p["chem_class"],
                    "mode": mode,
                    "amplitude": eps,
                })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Build E9' strain paths")
    parser.add_argument("--parents-csv", type=str, default="../results/parents.csv")
    parser.add_argument("--modes", type=str, nargs="+", default=MODES)
    parser.add_argument("--eps-tiers", type=float, nargs="+", default=EPS_TIERS)
    parser.add_argument("--output", type=str, default="../results/e9_strain_paths.csv")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parents = pd.read_csv(args.parents_csv)
    logger.info(f"Loaded {len(parents)} parents")

    paths = build_paths(parents, args.modes, args.eps_tiers)
    logger.info(f"Built {len(paths)} strain paths "
                f"({len(parents)} parents x {len(args.modes)} modes "
                f"x {len(args.eps_tiers)} amplitude tiers)")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    paths.to_csv(out_path, index=False)
    logger.info(f"Saved to {out_path}")


if __name__ == "__main__":
    main()

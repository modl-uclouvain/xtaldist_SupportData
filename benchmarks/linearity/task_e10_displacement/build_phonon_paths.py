#!/usr/bin/env python3
"""
E10' (displacement path) Tier-2 CONTROL path builder: real Gamma-point
phonon eigenvectors (ASE Phonons + ORB v3 MLIP), on a small subset of
parents.

Purpose: show the Tier-1 (random-direction) headline result is not an
artifact of the arbitrary random draw. Requires the orb_env conda
environment (orb-models, torch, ase) -- run this script inside orb_env,
separately from the main (ML39-env) Slurm submission.

Unlike Tier 1, computing a direction here needs the actual parent
Structure (6N supercell force evaluations per structure), so this script
loads structures directly and precomputes+saves each direction as a .npy
file; run_e10_displacement.py loads the .npy for mode="phonon" paths
instead of drawing a random direction.

Usage (inside orb_env):
    python build_phonon_paths.py --parents-csv ../results/parents.csv \
        --n-control 50 --max-n-atoms 10 --n-modes 3 \
        --directions-dir ../results/phonon_directions \
        --output ../results/e10_displacement_phonon_paths.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent.parent / "xtaldist-dev" / "src"
sys.path.insert(0, str(_SRC))
sys.path.insert(0, str(_HERE.parent.parent))
sys.path.insert(0, str(_HERE.parent))  # E_linearity/ for common.*

from common.data_loading import load_selected_structures, row_to_structure  # noqa: E402
from common.phonon_paths import gamma_phonon_directions  # noqa: E402

logger = logging.getLogger("e10_displacement.build_phonon_paths")

F_TIERS = [0.01, 0.02, 0.05, 0.10, 0.15]


def main():
    parser = argparse.ArgumentParser(description="Build E10' phonon (Tier-2 control) paths")
    parser.add_argument("--parents-csv", type=str, default="../results/parents.csv")
    parser.add_argument("--n-control", type=int, default=50)
    parser.add_argument("--max-n-atoms", type=int, default=10,
                        help="Restrict phonon control to small cells (cost)")
    parser.add_argument("--n-modes", type=int, default=3,
                        help="Lowest non-acoustic Gamma modes per structure")
    parser.add_argument("--f-tiers", type=float, nargs="+", default=F_TIERS)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--directions-dir", type=str,
                        default="../results/phonon_directions")
    parser.add_argument("--output", type=str,
                        default="../results/e10_displacement_phonon_paths.csv")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parents = pd.read_csv(args.parents_csv)
    parents = parents[parents["n_atoms"] <= args.max_n_atoms]
    rng = np.random.default_rng(args.seed)
    if len(parents) > args.n_control:
        parents = parents.sample(args.n_control, random_state=args.seed)
    logger.info(f"Selected {len(parents)} parents for phonon control "
                f"(n_atoms <= {args.max_n_atoms})")

    heavy = load_selected_structures(parents[["split", "row_idx"]])
    struct_map = {}
    for _, row in heavy.iterrows():
        struct_map[(row["split"], int(row["row_idx"]))] = row_to_structure(row)

    directions_dir = Path(args.directions_dir)
    directions_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for _, p in parents.iterrows():
        parent = struct_map.get((p["split"], int(p["row_idx"])))
        if parent is None:
            continue
        try:
            directions = gamma_phonon_directions(parent, n_modes=args.n_modes)
        except Exception as e:
            logger.warning(f"  {p['parent_id']}: phonon calc failed: "
                           f"{type(e).__name__}: {e}")
            continue

        for mode_idx, direction in enumerate(directions):
            npy_path = directions_dir / f"{p['parent_id']}_mode{mode_idx}.npy"
            np.save(npy_path, direction)
            for f_max in args.f_tiers:
                rows.append({
                    "path_id": f"e10p_{len(rows):06d}",
                    "task_type": "e10_displacement",
                    "parent_id": p["parent_id"],
                    "material_id": p["material_id"],
                    "split": p["split"],
                    "row_idx": p["row_idx"],
                    "sg": p["space_group"],
                    "n_atoms": p["n_atoms"],
                    "chem_class": p["chem_class"],
                    "mode": "phonon",
                    "mode_idx": mode_idx,
                    "direction_file": str(npy_path),
                    "amplitude": f_max,
                })
        logger.info(f"  {p['parent_id']}: {len(directions)} modes computed")

    paths = pd.DataFrame(rows)
    logger.info(f"Built {len(paths)} phonon-control paths")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    paths.to_csv(out_path, index=False)
    logger.info(f"Saved to {out_path}")


if __name__ == "__main__":
    main()

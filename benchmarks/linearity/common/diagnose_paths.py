#!/usr/bin/env python3
"""
Diagnostic script: pick a few paths and print the explicit R(S_x) block
norms, linear interpolation, and per-block delta(x) step-by-step.

This is for focused debugging of single-DOF experiments (E9, E10, E11).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Structure

# PYTHONPATH setup same as runners
_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent.parent / "xtaldist-dev" / "src"
sys.path.insert(0, str(_SRC))
sys.path.insert(0, str(_HERE.parent.parent))  # xtaldist_experiments/
sys.path.insert(0, str(_HERE.parent))          # E_linearity/

from common.data_loading import load_selected_structures, row_to_structure
from common.representations import LateFusionRep
from common.delta import compute_deltas
from common.path_generators import strain_path, displacement_path, chemistry_path

logger = logging.getLogger("diagnose_paths")
X_VALUES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def _make_build_fn_e9(path: dict):
    mode = path["mode"]
    eps_max = float(path["amplitude"])
    return lambda parent, x: strain_path(parent, mode, eps_max, x)


def _make_build_fn_e10(path: dict):
    from common.parent_search import _n_atoms_bucket  # not needed
    import hashlib
    import random
    seed = int(path["seed"])
    f_max = float(path["amplitude"])
    d_min = float(path["d_min"])
    rng = np.random.default_rng(seed)
    direction = rng.standard_normal(3 * path["n_atoms"])
    return lambda parent, x: displacement_path(parent, direction, f_max, d_min, x)


def _make_build_fn_e11(path: dict):
    from common.pettifor_scale import nearest_valid_substitute
    primary = path.get("primary_element")
    d = int(path["pettifor_distance"])
    scope = path.get("scope", "single_element")
    if scope == "single_element":
        target = nearest_valid_substitute(primary, d)
        sub_map = {primary: target} if target is not None else {}
    else:
        elements = str(path["elements"]).split(",")
        sub_map = {el: nearest_valid_substitute(el, d) for el in elements}
        sub_map = {k: v for k, v in sub_map.items() if v is not None and v != k}
    return lambda parent, x: chemistry_path(parent, sub_map, x)


def _make_build_fn(task: str, path: dict):
    if task == "e9_strain":
        return _make_build_fn_e9(path)
    if task == "e10_displacement":
        return _make_build_fn_e10(path)
    if task == "e11ext_chemistry":
        return _make_build_fn_e11(path)
    raise ValueError(f"Unknown task {task}")


def _row_to_structure_dict(row) -> dict:
    return row_to_structure(row).as_dict()


def diagnose(task: str, paths_csv: str, path_ids: list[str], k: int = 40) -> None:
    paths = pd.read_csv(paths_csv)
    paths = paths[paths["path_id"].isin(path_ids)].copy()
    if len(paths) != len(path_ids):
        missing = set(path_ids) - set(paths["path_id"])
        raise ValueError(f"Missing path_ids: {missing}")

    needed = {(r["split"], int(r["row_idx"])) for _, r in paths.iterrows()}
    needed_df = pd.DataFrame(sorted(needed), columns=["split", "row_idx"])
    heavy = load_selected_structures(needed_df)
    parent_dicts = {
        (row["split"], int(row["row_idx"])): _row_to_structure_dict(row)
        for _, row in heavy.iterrows()
    }
    logger.info(f"Loaded {len(parent_dicts)} parent structures")

    rep = LateFusionRep(k=k)

    for _, p in paths.iterrows():
        pid = p["path_id"]
        parent = Structure.from_dict(parent_dicts[(p["split"], int(p["row_idx"]))])
        build_fn = _make_build_fn(task, p.to_dict())

        s_end0 = build_fn(parent, 0.0)
        s_end1 = build_fn(parent, 1.0)
        blocks_0 = rep.blocks(s_end0)
        blocks_1 = rep.blocks(s_end1)

        print(f"\n{'='*80}")
        print(f"Path: {pid}  task: {task}")
        print(f"Parent: {p.get('material_id')}  n_atoms: {p.get('n_atoms')}  "
              f"amplitude/d: {p.get('amplitude')}  mode: {p.get('mode')}")
        print(f"{'='*80}")
        print(f"{'x':>4} | {'lc_geo':>10} | {'geo_shape':>10} | {'chem':>10} | "
              f"{'lc_lat':>10} | {'lat_shape':>10} | {'lc_ratio':>10} | "
              f"{'comp':>10}")

        for x in X_VALUES:
            s_x = build_fn(parent, x)
            blocks_x = rep.blocks(s_x)
            deltas = compute_deltas(blocks_x, blocks_0, blocks_1, x)
            line = (f"{x:4.1f} | "
                    f"{np.linalg.norm(blocks_x['lc_geo']):10.4e} | "
                    f"{np.linalg.norm(blocks_x['geo_shape']):10.4e} | "
                    f"{np.linalg.norm(blocks_x['chem']):10.4e} | "
                    f"{np.linalg.norm(blocks_x['lc_lat']):10.4e} | "
                    f"{np.linalg.norm(blocks_x['lat_shape']):10.4e} | "
                    f"{np.linalg.norm(blocks_x['lc_ratio']):10.4e} | "
                    f"{np.linalg.norm(blocks_x['composition']):10.4e}")
            print(line)
            if any(v > 1.0 or v < 0 for v in deltas.values()):
                print("  -> large delta:", {k: f"{v:.3e}" for k, v in deltas.items() if abs(v) > 1.0 or v < 0})


def main():
    parser = argparse.ArgumentParser(description="Diagnose single-DOF paths")
    parser.add_argument("--task", type=str, required=True,
                        choices=["e9_strain", "e10_displacement", "e11ext_chemistry"])
    parser.add_argument("--paths-csv", type=str, required=True)
    parser.add_argument("--path-ids", type=str, required=True,
                        help="Comma-separated list of path_ids to inspect")
    parser.add_argument("--k", type=int, default=40)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    diagnose(args.task, args.paths_csv, args.path_ids.split(","), k=args.k)


if __name__ == "__main__":
    main()

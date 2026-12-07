#!/usr/bin/env python3
"""
Comprehensive ablation: Where does the 2x2x2 supercell improvement come from?

WARNING: This diagnostic revealed that the supercell improvement is spurious.
The supercell floods the k-shortest distance list with same-species zero-distance
pairs, collapsing the chem block to near-zero and artificially deflating
delta_total.  The supercell parameter has been removed from the codebase.
This script is retained for historical reference.

delta_total is computed on the FULL vector (concatenation of all blocks).
This script computes per-block deltas AND the full-vector delta for
spatial, fixed_cell (no supercell), and fixed_cell+2x2x2, to isolate
exactly which block(s) benefit from the supercell.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SRC = ROOT.parent / "xtaldist-dev" / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(ROOT))

from pymatgen.core import Structure
from xtaldist.representation import structure_to_rep_late_fusion
from xtaldist.embeddings import Embedding
from common.data_loading import load_selected_structures, row_to_structure
from common.path_generators import build_chemistry_structure
from common.pettifor_scale import nearest_valid_substitute
from common.delta import _block_delta

X_VALUES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
K = 40


def compute_all_deltas(rep_x, rep_0, rep_1, x):
    """Compute per-block and total delta."""
    blocks = {
        "lc_geo": (np.array([rep_x.lc_geo]), np.array([rep_0.lc_geo]), np.array([rep_1.lc_geo])),
        "geo_shape": (rep_x.geo_shape, rep_0.geo_shape, rep_1.geo_shape),
        "chem": (rep_x.chem_embedding_dists, rep_0.chem_embedding_dists, rep_1.chem_embedding_dists),
        "lc_lat": (np.array([rep_x.lc_lat]), np.array([rep_0.lc_lat]), np.array([rep_1.lc_lat])),
        "lat_shape": (rep_x.lat_shape, rep_0.lat_shape, rep_1.lat_shape),
        "composition": (rep_x.composition_descriptor, rep_0.composition_descriptor, rep_1.composition_descriptor),
        "total": (rep_x.vector(), rep_0.vector(), rep_1.vector()),
    }
    deltas = {}
    for name, (bx, b0, b1) in blocks.items():
        deltas[f"delta_{name}"] = _block_delta(
            np.asarray(bx, dtype=float),
            np.asarray(b0, dtype=float),
            np.asarray(b1, dtype=float),
            x,
        )
    # Also compute endpoint distances for each block
    endpoint_dists = {}
    for name, (bx, b0, b1) in blocks.items():
        endpoint_dists[f"enddist_{name}"] = float(np.linalg.norm(
            np.asarray(b1, dtype=float) - np.asarray(b0, dtype=float)))
        endpoint_dists[f"scale_{name}"] = float(np.linalg.norm(np.asarray(b0, dtype=float)))
    return {**deltas, **endpoint_dists}


def main():
    paths = pd.read_csv(ROOT / "results" / "e11ext_chemistry_paths.csv")
    subset = paths[paths['scope'] == 'single_element'].head(30)
    needed = subset[['split', 'row_idx']].drop_duplicates()
    heavy = load_selected_structures(needed)
    parent_dicts = {
        (row['split'], int(row['row_idx'])): row_to_structure(row).as_dict()
        for _, row in heavy.iterrows()
    }

    configs = [
        ("spatial", {"chem_sort_mode": "off"}),
        ("fixed_cell", {"chem_sort_mode": "fixed_cell"}),
    ]

    all_rows = []
    for _, p in subset.iterrows():
        key = (p['split'], int(p['row_idx']))
        if key not in parent_dicts:
            continue
        parent = Structure.from_dict(parent_dicts[key])
        pid = p['path_id']
        d = int(p['pettifor_distance'])
        primary = p['primary_element']

        elements = sorted({str(list(site.species.keys())[0]) for site in parent})
        sub_map = {}
        for el in elements:
            if el != primary:
                continue
            target = nearest_valid_substitute(el, d)
            if target and target != el:
                sub_map[el] = target
        if not sub_map:
            continue

        site_mask = np.array(
            [str(list(site.species.keys())[0]) == primary for site in parent],
            dtype=bool)

        for conf_name, kwargs in configs:
            try:
                reps = {}
                for x in X_VALUES:
                    sx = build_chemistry_structure(parent, sub_map, x, site_mask)
                    if sx is None:
                        continue
                    rep = structure_to_rep_late_fusion(
                        sx, k=K, embedding=Embedding.MATTERVIAL,
                        embedding_composition=Embedding.MATTERVIAL,
                        sigmas=[],
                        chem_sort_mode=kwargs["chem_sort_mode"],
                        geo_multiplicity_average=True,
                        descriptor="global_mean",
                        with_metadata=False,
                    )
                    reps[x] = rep

                if 0.0 not in reps or 1.0 not in reps:
                    continue

                rep_0 = reps[0.0]
                rep_1 = reps[1.0]

                for x in X_VALUES:
                    if x not in reps:
                        continue
                    deltas = compute_all_deltas(reps[x], rep_0, rep_1, x)
                    row = {"path_id": pid, "config": conf_name, "x": x, **deltas}
                    all_rows.append(row)
            except Exception as e:
                print(f"  path {pid} config {conf_name}: ERROR: {e}")

    df = pd.DataFrame(all_rows)

    # Summary: mean delta by config and block
    print("=" * 100)
    print("MEAN DELTA BY CONFIG AND BLOCK (averaged over all x)")
    print("=" * 100)

    block_names = ["lc_geo", "geo_shape", "chem", "lc_lat", "lat_shape", "composition", "total"]
    print(f"\n{'config':<15}", end="")
    for b in block_names:
        print(f" {'delta_'+b:>14}", end="")
    print()
    print("-" * 120)

    for conf in ["spatial", "fixed_cell", "fc_2x2x2"]:
        sub = df[df["config"] == conf]
        print(f"{conf:<15}", end="")
        for b in block_names:
            col = f"delta_{b}"
            if col in sub.columns:
                print(f" {sub[col].mean():>14.6f}", end="")
            else:
                print(f" {'N/A':>14}", end="")
        print()

    # Endpoint distances
    print("\n" + "=" * 100)
    print("MEAN ENDPOINT DISTANCE ||R(1) - R(0)|| BY CONFIG AND BLOCK")
    print("=" * 100)

    print(f"\n{'config':<15}", end="")
    for b in block_names:
        print(f" {'enddist_'+b:>14}", end="")
    print()
    print("-" * 120)

    for conf in ["spatial", "fixed_cell", "fc_2x2x2"]:
        sub = df[(df["config"] == conf) & (df["x"] == 0.0)]  # only x=0 rows have endpoint dists
        print(f"{conf:<15}", end="")
        for b in block_names:
            col = f"enddist_{b}"
            if col in sub.columns:
                print(f" {sub[col].mean():>14.6f}", end="")
            else:
                print(f" {'N/A':>14}", end="")
        print()

    # Scale (||R(0)||)
    print("\n" + "=" * 100)
    print("MEAN BLOCK SCALE ||R(0)|| BY CONFIG AND BLOCK")
    print("=" * 100)

    print(f"\n{'config':<15}", end="")
    for b in block_names:
        print(f" {'scale_'+b:>14}", end="")
    print()
    print("-" * 120)

    for conf in ["spatial", "fixed_cell", "fc_2x2x2"]:
        sub = df[(df["config"] == conf) & (df["x"] == 0.0)]
        print(f"{conf:<15}", end="")
        for b in block_names:
            col = f"scale_{b}"
            if col in sub.columns:
                print(f" {sub[col].mean():>14.6f}", end="")
            else:
                print(f" {'N/A':>14}", end="")
        print()

    # Delta by x for total
    print("\n" + "=" * 100)
    print("DELTA_TOTAL BY X AND CONFIG")
    print("=" * 100)
    pivot = df.pivot_table(values="delta_total", index="x", columns="config", aggfunc="mean")
    print(pivot.to_string(float_format="%.6f"))

    # Delta by x for chem
    print("\nDELTA_CHEM BY X AND CONFIG")
    pivot_chem = df.pivot_table(values="delta_chem", index="x", columns="config", aggfunc="mean")
    print(pivot_chem.to_string(float_format="%.6f"))

    # Delta by x for lat_shape
    print("\nDELTA_LAT_SHAPE BY X AND CONFIG")
    pivot_lat = df.pivot_table(values="delta_lat_shape", index="x", columns="config", aggfunc="mean")
    print(pivot_lat.to_string(float_format="%.6f"))

    # The key: contribution of each block to delta_total
    # delta_total = ||full_x - linear_full|| / max(||full_1 - full_0||, floor)
    # The numerator is sqrt(sum of squared block nonlinearity residuals)
    # The denominator is sqrt(sum of squared block endpoint distances)
    print("\n" + "=" * 100)
    print("FRACTION OF TOTAL NUMERATOR ENERGY FROM EACH BLOCK")
    print("(How much each block contributes to the nonlinearity residual)")
    print("=" * 100)

    for conf in ["spatial", "fixed_cell", "fc_2x2x2"]:
        sub = df[df["config"] == conf]
        print(f"\n  {conf}:")
        for b in block_names:
            if b == "total":
                continue
            # Approximate: the block's contribution to the total numerator
            # is (delta_block * enddist_block)^2 / (delta_total * enddist_total)^2
            # But this isn't exact because of the floor. Let's compute it differently.
            # Actually, the numerator of delta_total is ||full_x - linear_full||
            # = sqrt(sum_blocks ||block_x - linear_block||^2)
            # And the numerator of delta_block is ||block_x - linear_block||
            # So the fraction is ||block_x - linear_block||^2 / ||full_x - linear_full||^2
            # = (delta_block * max(enddist_block, floor_block))^2 / (delta_total * max(enddist_total, floor_total))^2
            # This is approximate due to floors.
            pass

        # Better: compute it directly from the data
        # For each row, the block's residual = delta_block * denominator_block
        # The total residual = delta_total * denominator_total
        # fraction = residual_block^2 / total_residual^2
        for b in ["chem", "geo_shape", "lat_shape", "lc_lat", "composition"]:
            delta_col = f"delta_{b}"
            enddist_col = f"enddist_{b}"
            scale_col = f"scale_{b}"
            if delta_col not in sub.columns:
                continue
            # Compute the actual residual (numerator of delta)
            denom_floor = 0.01 * sub[scale_col].clip(lower=1.0)
            denom = sub[enddist_col].clip(lower=denom_floor)
            residual_block = sub[delta_col] * denom

            delta_total_col = "delta_total"
            enddist_total_col = "enddist_total"
            scale_total_col = "scale_total"
            denom_floor_total = 0.01 * sub[scale_total_col].clip(lower=1.0)
            denom_total = sub[enddist_total_col].clip(lower=denom_floor_total)
            residual_total = sub[delta_total_col] * denom_total

            # Fraction of energy
            mask = residual_total > 1e-12
            if mask.any():
                frac = (residual_block[mask]**2 / residual_total[mask]**2).mean()
                print(f"    {b:<15}: mean energy fraction = {frac:.4f} ({frac*100:.1f}%)")

    # Also check: does the supercell change the geo_shape block?
    print("\n" + "=" * 100)
    print("GEOMETRIC BLOCK COMPARISON: Does supercell affect geo_shape?")
    print("=" * 100)
    for x in [0.0, 0.5, 1.0]:
        sub = df[df["x"] == x]
        for conf in ["spatial", "fixed_cell", "fc_2x2x2"]:
            s = sub[sub["config"] == conf]
            if len(s) > 0:
                print(f"  x={x:.1f} {conf:<15}: delta_geo_shape={s['delta_geo_shape'].mean():.6f}, "
                      f"enddist_geo_shape={s['enddist_geo_shape'].mean():.6f}, "
                      f"scale_geo_shape={s['scale_geo_shape'].mean():.6f}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Diagnostic: Why does 2x2x2 supercell improve primitive lattice recovery
in the E11 chemistry experiment?

WARNING: The supercell improvement was found to be spurious — it comes from
same-species zero-distance pairs flooding the k-shortest distance list in the
chem block, not from better primitive lattice recovery.  The supercell
parameter has been removed from the codebase.  This script is retained for
historical reference.

The primitive_lattice function works by:
1. Finding same-species difference vectors (candidate translations)
2. Checking which are true symmetry translations (map structure onto itself)
3. LLL-reducing the generating set (translations + cell vectors)
4. Selecting 3 shortest independent vectors matching target_vol = V_cell / N_translations

The key insight: the algorithm uses species labels to find translations.
In E11, species change along the path. If a species change causes a
different set of symmetry translations to be found, the recovered primitive
lattice changes, causing a "lattice block leak".

This script directly tests:
A) Whether primitive_lattice recovers the same cell for a structure and its 2x2x2 supercell
B) Whether species substitution changes the recovered primitive (with and without supercell)
C) How many symmetry translations are found in each case
D) The actual lattice AMD delta between x=0 and x=1 structures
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
from xtaldist.lattice import primitive_lattice, lattice_amd, _lll_reduce_rectangular
from common.data_loading import load_selected_structures, row_to_structure
from common.path_generators import build_chemistry_structure
from common.pettifor_scale import nearest_valid_substitute


def analyze_primitive_recovery(cell, frac, species, label=""):
    """Run primitive_lattice and return diagnostic info."""
    cell = np.asarray(cell, float)
    frac = np.mod(np.asarray(frac, float), 1.0)
    species = list(species)
    n = len(frac)

    # Step 1: candidate translations (same-species diff to atom 0)
    ref_sp = species[0]
    cand = [frac[i] - frac[0] for i in range(n) if species[i] == ref_sp]

    # Step 2: check which are symmetry translations
    def is_symmetry_translation(t):
        shifted = np.mod(frac + t, 1.0)
        for i in range(n):
            diff = np.mod(shifted[i] - frac + 0.5, 1.0) - 0.5
            dist = np.linalg.norm(diff @ cell, axis=1)
            hits = np.where(dist < 1e-4)[0]
            if not any(species[j] == species[i] for j in hits):
                return False
        return True

    good = [t for t in cand if is_symmetry_translation(t)]
    n_trans = len(good)
    target_vol = abs(np.linalg.det(cell)) / n_trans if n_trans > 0 else abs(np.linalg.det(cell))

    # Step 3: LLL reduce
    gens = [t @ cell for t in good if np.linalg.norm(t @ cell) > 1e-4]
    gens.extend(list(cell))
    gens = np.array(gens)
    reduced = _lll_reduce_rectangular(gens)

    # Step 4: recover primitive
    try:
        prim = primitive_lattice(cell, frac, species, tol=1e-4)
        prim_ok = True
    except Exception as e:
        prim = cell
        prim_ok = False
        print(f"  [{label}] primitive_lattice FAILED: {e}")

    amd_lat = lattice_amd(prim, k=40)
    cell_vol = abs(np.linalg.det(cell))
    prim_vol = abs(np.linalg.det(prim))

    return {
        "label": label,
        "n_atoms": n,
        "n_species_types": len(set(species)),
        "n_candidates": len(cand),
        "n_translations": n_trans,
        "target_vol": target_vol,
        "cell_vol": cell_vol,
        "prim_vol": prim_vol,
        "vol_ratio": cell_vol / prim_vol if prim_vol > 0 else float('inf'),
        "prim_ok": prim_ok,
        "prim_cell": prim,
        "amd_lat": amd_lat,
        "n_generators": len(gens),
        "n_reduced": len(reduced),
    }


def compare_amd(amd1, amd2):
    """Relative L2 distance between two AMD vectors."""
    diff = np.linalg.norm(amd1 - amd2)
    scale = max(np.linalg.norm(amd1), 1e-10)
    return diff / scale


def main():
    # Load a few E11 paths
    paths = pd.read_csv(ROOT / "results" / "e11ext_chemistry_paths.csv")
    subset = paths[paths['scope'] == 'single_element'].head(20)
    needed = subset[['split', 'row_idx']].drop_duplicates()
    heavy = load_selected_structures(needed)
    parent_dicts = {
        (row['split'], int(row['row_idx'])): row_to_structure(row).as_dict()
        for _, row in heavy.iterrows()
    }

    results = []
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

        # Build x=0 (parent) and x=1 (fully substituted)
        s0 = build_chemistry_structure(parent, sub_map, 0.0, site_mask)
        s1 = build_chemistry_structure(parent, sub_map, 1.0, site_mask)
        if s0 is None or s1 is None:
            continue

        # Also build x=0.5 (halfway)
        s05 = build_chemistry_structure(parent, sub_map, 0.5, site_mask)
        if s05 is None:
            continue

        # --- Without supercell ---
        info_0 = analyze_primitive_recovery(
            s0.lattice.matrix, s0.frac_coords,
            [str(list(s.species.keys())[0]) for s in s0],
            label=f"path{pid} x=0 no-sc")
        info_1 = analyze_primitive_recovery(
            s1.lattice.matrix, s1.frac_coords,
            [str(list(s.species.keys())[0]) for s in s1],
            label=f"path{pid} x=1 no-sc")
        info_05 = analyze_primitive_recovery(
            s05.lattice.matrix, s05.frac_coords,
            [str(list(s.species.keys())[0]) for s in s05],
            label=f"path{pid} x=0.5 no-sc")

        # --- With 2x2x2 supercell ---
        s0_sc = s0 * (2, 2, 2)
        s1_sc = s1 * (2, 2, 2)
        s05_sc = s05 * (2, 2, 2)

        info_0_sc = analyze_primitive_recovery(
            s0_sc.lattice.matrix, s0_sc.frac_coords,
            [str(list(s.species.keys())[0]) for s in s0_sc],
            label=f"path{pid} x=0 2x2x2")
        info_1_sc = analyze_primitive_recovery(
            s1_sc.lattice.matrix, s1_sc.frac_coords,
            [str(list(s.species.keys())[0]) for s in s1_sc],
            label=f"path{pid} x=1 2x2x2")
        info_05_sc = analyze_primitive_recovery(
            s05_sc.lattice.matrix, s05_sc.frac_coords,
            [str(list(s.species.keys())[0]) for s in s05_sc],
            label=f"path{pid} x=0.5 2x2x2")

        # Compare primitive lattices
        amd_delta_no_sc = compare_amd(info_0["amd_lat"], info_1["amd_lat"])
        amd_delta_sc = compare_amd(info_0_sc["amd_lat"], info_1_sc["amd_lat"])

        # Also compare x=0 vs x=0.5 (the worst case for nonlinearity)
        amd_delta_05_no_sc = compare_amd(info_0["amd_lat"], info_05["amd_lat"])
        amd_delta_05_sc = compare_amd(info_0_sc["amd_lat"], info_05_sc["amd_lat"])

        # Check if the primitive is the same for x=0 and x=1 (no species change effect)
        prim_same_no_sc = np.allclose(info_0["prim_cell"], info_1["prim_cell"], atol=1e-3)
        prim_same_sc = np.allclose(info_0_sc["prim_cell"], info_1_sc["prim_cell"], atol=1e-3)

        row = {
            "path_id": pid,
            "primary": primary,
            "sub": sub_map.get(primary, "?"),
            "n_atoms": len(s0),
            "n_atoms_sc": len(s0_sc),
            # No supercell
            "n_trans_0": info_0["n_translations"],
            "n_trans_1": info_1["n_translations"],
            "n_trans_05": info_05["n_translations"],
            "vol_ratio_0": info_0["vol_ratio"],
            "vol_ratio_1": info_1["vol_ratio"],
            "prim_same_01": prim_same_no_sc,
            "amd_delta_01_no_sc": amd_delta_no_sc,
            "amd_delta_05_no_sc": amd_delta_05_no_sc,
            # With supercell
            "n_trans_0_sc": info_0_sc["n_translations"],
            "n_trans_1_sc": info_1_sc["n_translations"],
            "n_trans_05_sc": info_05_sc["n_translations"],
            "vol_ratio_0_sc": info_0_sc["vol_ratio"],
            "vol_ratio_1_sc": info_1_sc["vol_ratio"],
            "prim_same_01_sc": prim_same_sc,
            "amd_delta_01_sc": amd_delta_sc,
            "amd_delta_05_sc": amd_delta_05_sc,
        }
        results.append(row)

        # Detailed print for first 5 paths
        if len(results) <= 5:
            print(f"\n--- Path {pid}: {primary} -> {sub_map.get(primary, '?')} ---")
            print(f"  No supercell ({len(s0)} atoms):")
            print(f"    x=0: n_trans={info_0['n_translations']}, vol_ratio={info_0['vol_ratio']:.1f}, "
                  f"n_gens={info_0['n_generators']}, n_reduced={info_0['n_reduced']}")
            print(f"    x=1: n_trans={info_1['n_translations']}, vol_ratio={info_1['vol_ratio']:.1f}, "
                  f"n_gens={info_1['n_generators']}, n_reduced={info_1['n_reduced']}")
            print(f"    x=0.5: n_trans={info_05['n_translations']}, vol_ratio={info_05['vol_ratio']:.1f}")
            print(f"    prim_same(0,1)={prim_same_no_sc}, amd_delta(0,1)={amd_delta_no_sc:.6f}, "
                  f"amd_delta(0,0.5)={amd_delta_05_no_sc:.6f}")
            print(f"  2x2x2 supercell ({len(s0_sc)} atoms):")
            print(f"    x=0: n_trans={info_0_sc['n_translations']}, vol_ratio={info_0_sc['vol_ratio']:.1f}, "
                  f"n_gens={info_0_sc['n_generators']}, n_reduced={info_0_sc['n_reduced']}")
            print(f"    x=1: n_trans={info_1_sc['n_translations']}, vol_ratio={info_1_sc['vol_ratio']:.1f}, "
                  f"n_gens={info_1_sc['n_generators']}, n_reduced={info_1_sc['n_reduced']}")
            print(f"    x=0.5: n_trans={info_05_sc['n_translations']}, vol_ratio={info_05_sc['vol_ratio']:.1f}")
            print(f"    prim_same(0,1)={prim_same_sc}, amd_delta(0,1)={amd_delta_sc:.6f}, "
                  f"amd_delta(0,0.5)={amd_delta_05_sc:.6f}")

            # Show the actual primitive cells
            print(f"  Primitive cells (no sc):")
            print(f"    x=0: {info_0['prim_cell'].round(4)}")
            print(f"    x=1: {info_1['prim_cell'].round(4)}")
            print(f"  Primitive cells (2x2x2):")
            print(f"    x=0: {info_0_sc['prim_cell'].round(4)}")
            print(f"    x=1: {info_1_sc['prim_cell'].round(4)}")

    df = pd.DataFrame(results)

    print("\n" + "=" * 80)
    print("SUMMARY STATISTICS")
    print("=" * 80)

    print(f"\nN paths analyzed: {len(df)}")

    print("\n--- Without supercell ---")
    print(f"  n_trans(x=0):  mean={df['n_trans_0'].mean():.1f}, median={df['n_trans_0'].median():.0f}, "
          f"min={df['n_trans_0'].min()}, max={df['n_trans_0'].max()}")
    print(f"  n_trans(x=1):  mean={df['n_trans_1'].mean():.1f}, median={df['n_trans_1'].median():.0f}, "
          f"min={df['n_trans_1'].min()}, max={df['n_trans_1'].max()}")
    print(f"  n_trans(x=0.5): mean={df['n_trans_05'].mean():.1f}, median={df['n_trans_05'].median():.0f}")
    print(f"  vol_ratio(x=0): mean={df['vol_ratio_0'].mean():.1f}")
    print(f"  vol_ratio(x=1): mean={df['vol_ratio_1'].mean():.1f}")
    print(f"  prim_same(0,1): {df['prim_same_01'].sum()}/{len(df)} ({df['prim_same_01'].mean()*100:.1f}%)")
    print(f"  amd_delta(0,1):  mean={df['amd_delta_01_no_sc'].mean():.6f}, max={df['amd_delta_01_no_sc'].max():.6f}")
    print(f"  amd_delta(0,0.5): mean={df['amd_delta_05_no_sc'].mean():.6f}, max={df['amd_delta_05_no_sc'].max():.6f}")

    print("\n--- With 2x2x2 supercell ---")
    print(f"  n_trans(x=0):  mean={df['n_trans_0_sc'].mean():.1f}, median={df['n_trans_0_sc'].median():.0f}, "
          f"min={df['n_trans_0_sc'].min()}, max={df['n_trans_0_sc'].max()}")
    print(f"  n_trans(x=1):  mean={df['n_trans_1_sc'].mean():.1f}, median={df['n_trans_1_sc'].median():.0f}, "
          f"min={df['n_trans_1_sc'].min()}, max={df['n_trans_1_sc'].max()}")
    print(f"  n_trans(x=0.5): mean={df['n_trans_05_sc'].mean():.1f}, median={df['n_trans_05_sc'].median():.0f}")
    print(f"  vol_ratio(x=0): mean={df['vol_ratio_0_sc'].mean():.1f}")
    print(f"  vol_ratio(x=1): mean={df['vol_ratio_1_sc'].mean():.1f}")
    print(f"  prim_same(0,1): {df['prim_same_01_sc'].sum()}/{len(df)} ({df['prim_same_01_sc'].mean()*100:.1f}%)")
    print(f"  amd_delta(0,1):  mean={df['amd_delta_01_sc'].mean():.6f}, max={df['amd_delta_01_sc'].max():.6f}")
    print(f"  amd_delta(0,0.5): mean={df['amd_delta_05_sc'].mean():.6f}, max={df['amd_delta_05_sc'].max():.6f}")

    # Cases where primitive changed
    changed = df[~df['prim_same_01']]
    changed_sc = df[~df['prim_same_01_sc']]
    print(f"\n--- Primitive changed between x=0 and x=1 ---")
    print(f"  No supercell:  {len(changed)}/{len(df)} cases ({len(changed)/len(df)*100:.1f}%)")
    print(f"  2x2x2 supercell: {len(changed_sc)}/{len(df)} cases ({len(changed_sc)/len(df)*100:.1f}%)")

    if len(changed) > 0:
        print(f"\n  Cases where prim changed (no sc) but NOT with supercell:")
        fixed = changed[changed['prim_same_01_sc']]
        print(f"    {len(fixed)}/{len(changed)} cases fixed by supercell")
        if len(fixed) > 0:
            for _, r in fixed.iterrows():
                print(f"    path {r['path_id']}: {r['primary']}->{r['sub']}, "
                      f"n_trans 0->1: {r['n_trans_0']}->{r['n_trans_1']} (no sc), "
                      f"{r['n_trans_0_sc']}->{r['n_trans_1_sc']} (sc)")

    # Cases where n_trans changed
    trans_changed = df[df['n_trans_0'] != df['n_trans_1']]
    trans_changed_sc = df[df['n_trans_0_sc'] != df['n_trans_1_sc']]
    print(f"\n--- n_translations changed between x=0 and x=1 ---")
    print(f"  No supercell:  {len(trans_changed)}/{len(df)} cases")
    print(f"  2x2x2 supercell: {len(trans_changed_sc)}/{len(df)} cases")

    if len(trans_changed) > 0:
        print(f"\n  Details (no supercell, n_trans changed):")
        for _, r in trans_changed.iterrows():
            print(f"    path {r['path_id']}: {r['primary']}->{r['sub']}, "
                  f"n_trans: {r['n_trans_0']}->{r['n_trans_1']}, "
                  f"vol_ratio: {r['vol_ratio_0']:.0f}->{r['vol_ratio_1']:.0f}, "
                  f"amd_delta: {r['amd_delta_01_no_sc']:.6f} (sc: {r['amd_delta_01_sc']:.6f})")

    # The real question: does the supercell change the AMD delta?
    print(f"\n--- AMD delta comparison (the actual metric) ---")
    print(f"  amd_delta(0,1) no-sc:  mean={df['amd_delta_01_no_sc'].mean():.8f}")
    print(f"  amd_delta(0,1) 2x2x2:  mean={df['amd_delta_01_sc'].mean():.8f}")
    print(f"  amd_delta(0,0.5) no-sc: mean={df['amd_delta_05_no_sc'].mean():.8f}")
    print(f"  amd_delta(0,0.5) 2x2x2: mean={df['amd_delta_05_sc'].mean():.8f}")
    print(f"  Ratio (sc/no-sc) for delta(0,1):   {df['amd_delta_01_sc'].mean() / max(df['amd_delta_01_no_sc'].mean(), 1e-12):.4f}")
    print(f"  Ratio (sc/no-sc) for delta(0,0.5): {df['amd_delta_05_sc'].mean() / max(df['amd_delta_05_no_sc'].mean(), 1e-12):.4f}")


if __name__ == "__main__":
    main()

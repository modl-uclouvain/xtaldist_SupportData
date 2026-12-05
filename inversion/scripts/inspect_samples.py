#!/usr/bin/env python3
"""Inspect specific samples to understand occupation values."""
import h5py
import numpy as np
from wyckoff_database_real import get_real_wyckoff_database

db = get_real_wyckoff_database()
letters = [chr(ord('a') + i) if i < 26 else 'α' for i in range(27)]

cache = "cache/train_full_mattervial_pca_d40_k200_klat200_compmattervial_cache.h5"

with h5py.File(cache, "r") as f:
    for idx in [10, 12]:
        count = int(f["count"][idx])
        sg = int(f["sg"][idx])
        hist = f["wyckoff_hist"][idx]
        occ = f["occupation"][idx]
        comp = f["composition_histogram"][idx]
        assignment = f["assignment_matrix"][idx]

        z = db.get_centering_factor(sg)

        print(f"\n{'='*70}")
        print(f"Sample {idx}: N={count}, SG={sg}, Z={z}")
        print(f"{'='*70}")

        print(f"\n  {'site':>4} {'letter':>6} {'orbit':>5} {'conv_mult':>9} {'prim_mult':>9} "
              f"{'atoms':>5} {'occ_conv':>8} {'occ_prim':>8} {'elements':>20}")
        print(f"  {'─'*4} {'─'*6} {'─'*5} {'─'*9} {'─'*9} {'─'*5} {'─'*8} {'─'*8} {'─'*20}")

        for site in range(27):
            if hist[site] > 0:
                letter = letters[site]
                orbit_count = int(hist[site])
                conv_mult = db.get_multiplicity(sg, letter)
                prim_mult = conv_mult / z
                atoms_at_site = int(assignment[:, site].sum())
                occ_conv = occ[site]
                occ_prim = occ_conv * z  # what it would be after adjustment

                # which elements are at this site
                elem_indices = np.where(assignment[:, site] > 0)[0]
                elem_str = ", ".join(f"el{e}({int(assignment[e, site])})" for e in elem_indices)

                print(f"  {site:4d} {letter:>6} {orbit_count:5d} {conv_mult:9.0f} {prim_mult:9.1f} "
                      f"{atoms_at_site:5d} {occ_conv:8.4f} {occ_prim:8.4f} {elem_str:>20}")

        total_atoms = int(comp.sum())
        total_from_assignment = int(assignment.sum())
        print(f"\n  Total atoms: count={count}, composition_sum={total_atoms}, assignment_sum={total_from_assignment}")
        print(f"  After adjust_cache_occupation.py: all occ_prim values will be integers or close to it")

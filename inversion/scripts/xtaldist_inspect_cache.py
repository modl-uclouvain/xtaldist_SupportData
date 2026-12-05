#!/usr/bin/env python3
"""Inspect HDF5 cache contents and verify compatibility with N/SG and Wyckoff ranker architectures."""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np


def inspect_cache(cache_path, n_samples=10):
    cache_path = Path(cache_path)
    if not cache_path.exists():
        raise FileNotFoundError(f"Cache not found: {cache_path}")
    print(f"\n{'='*80}")
    print(f"Cache: {cache_path}")
    print(f"{'='*80}")
    with h5py.File(cache_path, "r") as handle:
        keys = sorted(handle.keys())
        shapes = {key: handle[key].shape for key in keys}
        print(f"\nDatasets ({len(keys)}):")
        for key in keys:
            dataset = handle[key]
            shape = dataset.shape
            dtype = dataset.dtype
            print(f"  {key:20s} {str(shape):20s} {dtype}")

        # --- Full label statistics ---
        print(f"\n{'─'*80}")
        print("LABEL STATISTICS (full dataset)")
        print(f"{'─'*80}")

        if "count" in handle:
            counts = handle["count"][:]
            unique, ucounts = np.unique(counts, return_counts=True)
            print(f"\n  count:")
            print(f"    min={counts.min()} max={counts.max()} unique={len(unique)}")
            print(f"    distribution:")
            for u, c in zip(unique, ucounts):
                print(f"      N={u:3d}: {c:7d} ({100*c/len(counts):.2f}%)")

        if "sg" in handle:
            sgs = handle["sg"][:]
            unique, ucounts = np.unique(sgs, return_counts=True)
            print(f"\n  sg:")
            print(f"    min={sgs.min()} max={sgs.max()} unique={len(unique)}")
            print(f"    distribution (top 20):")
            sorted_idx = np.argsort(ucounts)[::-1]
            for idx in sorted_idx[:20]:
                print(f"      SG={unique[idx]:3d}: {ucounts[idx]:7d} ({100*ucounts[idx]/len(sgs):.2f}%)")

        if "wyckoff_hist" in handle:
            histograms = handle["wyckoff_hist"][:]
            integer_check = np.allclose(histograms, np.rint(histograms))
            print(f"\n  wyckoff_hist:")
            print(f"    shape={histograms.shape}")
            print(f"    min={histograms.min():.4f} max={histograms.max():.4f}")
            print(f"    integer-valued: {integer_check}")
            print(f"    per-site statistics (27 sites):")
            for i in range(27):
                col = histograms[:, i]
                nonzero = np.count_nonzero(col)
                if nonzero > 0:
                    print(f"      site {i:2d}: nonzero={nonzero:7d} ({100*nonzero/len(col):.2f}%) min={col[col>0].min():.0f} max={col.max():.0f}")

        if "occupation" in handle:
            occupations = handle["occupation"][:]
            print(f"\n  occupation:")
            print(f"    shape={occupations.shape}")
            print(f"    min={occupations.min():.4f} max={occupations.max():.4f}")
            print(f"    per-site statistics (27 sites):")
            for i in range(27):
                col = occupations[:, i]
                nonzero = np.count_nonzero(col)
                if nonzero > 0:
                    print(f"      site {i:2d}: nonzero={nonzero:7d} ({100*nonzero/len(col):.2f}%) min={col[col>0].min():.4f} max={col.max():.4f}")

        if "composition_histogram" in handle:
            comp_hist = handle["composition_histogram"][:]
            print(f"\n  composition_histogram:")
            print(f"    shape={comp_hist.shape}")
            print(f"    min={comp_hist.min():.4f} max={comp_hist.max():.4f}")
            print(f"    per-element nonzero counts (89 elements, top 20):")
            elem_nonzero = [(i, np.count_nonzero(comp_hist[:, i])) for i in range(89)]
            elem_nonzero.sort(key=lambda x: x[1], reverse=True)
            for elem_idx, cnt in elem_nonzero[:20]:
                print(f"      element {elem_idx:2d}: nonzero={cnt:7d} ({100*cnt/len(comp_hist):.2f}%)")

        if "assignment_matrix" in handle:
            assignment = handle["assignment_matrix"][:]
            print(f"\n  assignment_matrix:")
            print(f"    shape={assignment.shape}")
            print(f"    min={assignment.min():.4f} max={assignment.max():.4f}")
            nonzero = np.count_nonzero(assignment)
            total = assignment.size
            print(f"    nonzero={nonzero}/{total} ({100*nonzero/total:.4f}%)")

        if "r_vector" in handle:
            r_vector = handle["r_vector"][:]
            print(f"\n  r_vector:")
            print(f"    shape={r_vector.shape}")
            print(f"    min={r_vector.min():.4f} max={r_vector.max():.4f}")
            print(f"    mean={r_vector.mean():.4f} std={r_vector.std():.4f}")

        if "lattice_params" in handle:
            lattice = handle["lattice_params"][:]
            print(f"\n  lattice_params:")
            print(f"    shape={lattice.shape}")
            print(f"    per-parameter statistics:")
            labels = ["a", "b", "c", "alpha", "beta", "gamma"]
            for i in range(6):
                col = lattice[:, i]
                print(f"      {labels[i]:6s}: min={col.min():.4f} max={col.max():.4f} mean={col.mean():.4f} std={col.std():.4f}")

        if "amd_geom" in handle:
            amd = handle["amd_geom"][:]
            print(f"\n  amd_geom:")
            print(f"    shape={amd.shape}")
            print(f"    min={amd.min():.4f} max={amd.max():.4f} mean={amd.mean():.4f}")

        if "amd_chem" in handle:
            amd = handle["amd_chem"][:]
            print(f"\n  amd_chem:")
            print(f"    shape={amd.shape}")
            print(f"    min={amd.min():.4f} max={amd.max():.4f} mean={amd.mean():.4f}")

        if "amd_lat" in handle:
            amd = handle["amd_lat"][:]
            print(f"\n  amd_lat:")
            print(f"    shape={amd.shape}")
            print(f"    min={amd.min():.4f} max={amd.max():.4f} mean={amd.mean():.4f}")

        if "chem_emb" in handle:
            chem = handle["chem_emb"][:]
            print(f"\n  chem_emb:")
            print(f"    shape={chem.shape}")
            print(f"    min={chem.min():.4f} max={chem.max():.4f} mean={chem.mean():.4f}")

        if "pymatgen_prim_params" in handle:
            pym = handle["pymatgen_prim_params"][:]
            print(f"\n  pymatgen_prim_params:")
            print(f"    shape={pym.shape}")
            print(f"    per-parameter statistics:")
            for i in range(6):
                col = pym[:, i]
                print(f"      {labels[i]:6s}: min={col.min():.4f} max={col.max():.4f} mean={col.mean():.4f}")

        if "cached" in handle:
            cached = handle["cached"][:]
            print(f"\n  cached:")
            print(f"    shape={cached.shape}")
            print(f"    True={np.count_nonzero(cached)}/{len(cached)}")

        # --- Detailed per-sample dump ---
        print(f"\n{'─'*80}")
        print(f"DETAILED SAMPLE DUMP (first {n_samples} samples)")
        print(f"{'─'*80}")

        for idx in range(min(n_samples, len(handle["count"]))):
            count = int(handle["count"][idx])
            sg = int(handle["sg"][idx])
            hist = handle["wyckoff_hist"][idx]
            occ = handle["occupation"][idx]
            lat = handle["lattice_params"][idx]
            comp = handle["composition_histogram"][idx]
            assignment = handle["assignment_matrix"][idx]

            print(f"\n  Sample {idx}:")
            print(f"    count (N) = {count}")
            print(f"    sg        = {sg}")
            print(f"    lattice   = [{', '.join(f'{x:.4f}' for x in lat)}]")
            print(f"    wyckoff_hist (27):")
            nonzero_sites = [(i, int(hist[i])) for i in range(27) if hist[i] > 0]
            for site, val in nonzero_sites:
                print(f"      site {site:2d}: orbit_count={val} occupation={occ[site]:.4f}")
            hist_sum = int(hist.sum())
            print(f"    sum(orbit_counts) = {hist_sum}")
            print(f"    composition_histogram (nonzero):")
            nonzero_elems = [(i, comp[i]) for i in range(89) if comp[i] > 0]
            for elem, val in nonzero_elems:
                print(f"      element {elem:2d}: {val:.4f}")
            comp_sum = comp.sum()
            print(f"    sum(composition) = {comp_sum:.4f}")
            print(f"    assignment_matrix (nonzero):")
            am_nonzero = [(e, w, assignment[e, w]) for e in range(89) for w in range(27) if assignment[e, w] > 0]
            for elem, site, val in am_nonzero:
                print(f"      element {elem:2d} -> site {site:2d}: {val:.4f}")

    return shapes


def main():
    parser = argparse.ArgumentParser(description="Inspect HDF5 cache contents")
    parser.add_argument("cache", type=Path, help="Path to cache file")
    parser.add_argument("--output", type=Path, default=None, help="Output JSON file")
    parser.add_argument("--n-samples", type=int, default=10, help="Number of detailed per-sample dumps")
    args = parser.parse_args()
    shapes = inspect_cache(args.cache, n_samples=args.n_samples)
    if args.output is not None:
        with open(args.output, "w") as handle:
            json.dump(str(args.cache) + ": " + str(shapes), handle, indent=2)


if __name__ == "__main__":
    main()

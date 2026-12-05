#!/usr/bin/env python3
"""Debug pyxtal structure reconstruction for a single sample.

Goal: understand why pyxtal fails for certain structures and find the right
settings to make it succeed. This is NOT about cheating for a specific structure
but about correctly posing the problem to pyxtal.

Key findings so far:
1. The cache has TWO lattice parameter sets:
   - `lattice_params`: recovered from AMD lattice fingerprint (may be imprecise)
   - `pymatgen_prim_params`: the actual primitive cell from pymatgen
2. We were passing `lattice_params` (recovered) to pyxtal, which can be very
   different from the real cell. This causes pyxtal to fail distance checks.
3. For centered space groups, we need to decide: primitive or conventional cell.
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent / "common"))
_sys.path.insert(0, str(_Path(__file__).resolve().parent / "n_sg"))
_sys.path.insert(0, str(_Path(__file__).resolve().parent / "wyckoff"))
_sys.path.insert(0, str(_Path(__file__).resolve().parent / "transport"))

import os
from pathlib import Path
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

import h5py
import numpy as np
import pandas as pd
import torch
from pymatgen.core import Structure, Lattice, Composition
from pymatgen.symmetry.groups import SpaceGroup as PMGSpaceGroup
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

from wyckoff_database_real import get_real_wyckoff_database
from wyckoff_masks import IDX_TO_WYCKOFF

WYCKOFF_DB = get_real_wyckoff_database()

from pyxtal import pyxtal
from pyxtal.lattice import Lattice as PXLattice

from eval_pipeline import ELEMENT_LIST


def build_orbit_specs_conventional(sg, wyckoff_hist, transport_matrix, num_elements=89,
                                   threshold=0.05):
    """Build orbit specs with conventional multiplicities."""
    centering = WYCKOFF_DB.get_centering_factor(sg)
    orbit_specs = []
    for site_idx in range(27):
        count = int(wyckoff_hist[site_idx])
        if count <= 0:
            continue
        letter = IDX_TO_WYCKOFF[site_idx]
        prim_mult = WYCKOFF_DB.get_primitive_multiplicity(sg, letter)
        conv_mult = int(round(prim_mult * centering))

        site_dist = transport_matrix[site_idx]
        total = site_dist.sum()
        site_frac = site_dist / total if total > 1e-8 else site_dist

        comp = {}
        for ei in range(num_elements):
            if site_frac[ei] >= threshold:
                comp[ELEMENT_LIST[ei]] = float(site_frac[ei])
        if not comp:
            ei = int(site_dist.argmax())
            comp[ELEMENT_LIST[ei]] = 1.0
        comp_sum = sum(comp.values())
        if comp_sum > 1e-8:
            comp = {e: v / comp_sum for e, v in comp.items()}

        dominant = max(comp.items(), key=lambda x: x[1])[0]

        for orbit_idx in range(count):
            orbit_specs.append({
                "letter": letter,
                "multiplicity": conv_mult,
                "composition": comp,
                "dominant": dominant,
                "site_idx": site_idx,
                "orbit_idx": orbit_idx,
            })
    return orbit_specs


def build_orbit_specs_primitive(sg, wyckoff_hist, transport_matrix, num_elements=89,
                                threshold=0.05):
    """Build orbit specs with primitive multiplicities."""
    orbit_specs = []
    for site_idx in range(27):
        count = int(wyckoff_hist[site_idx])
        if count <= 0:
            continue
        letter = IDX_TO_WYCKOFF[site_idx]
        prim_mult = int(WYCKOFF_DB.get_primitive_multiplicity(sg, letter))

        site_dist = transport_matrix[site_idx]
        total = site_dist.sum()
        site_frac = site_dist / total if total > 1e-8 else site_dist

        comp = {}
        for ei in range(num_elements):
            if site_frac[ei] >= threshold:
                comp[ELEMENT_LIST[ei]] = float(site_frac[ei])
        if not comp:
            ei = int(site_dist.argmax())
            comp[ELEMENT_LIST[ei]] = 1.0
        comp_sum = sum(comp.values())
        if comp_sum > 1e-8:
            comp = {e: v / comp_sum for e, v in comp.items()}

        dominant = max(comp.items(), key=lambda x: x[1])[0]

        for orbit_idx in range(count):
            orbit_specs.append({
                "letter": letter,
                "multiplicity": prim_mult,
                "composition": comp,
                "dominant": dominant,
                "site_idx": site_idx,
                "orbit_idx": orbit_idx,
            })
    return orbit_specs


def try_pyxtal(sg, species, numIons, lattice_params, sites, conventional=True,
               max_count=10, t_factor=1.0, force_symmetry=False, label=""):
    """Try pyxtal.from_random with given settings and report result."""
    a, b, c, alpha, beta, gamma = lattice_params
    try:
        sg_obj = PMGSpaceGroup.from_int_number(sg)
        system = sg_obj.crystal_system
    except Exception:
        system = "triclinic"
    ltype = "hexagonal" if system == "trigonal" else system

    try:
        pxlat = PXLattice.from_para(a, b, c, alpha, beta, gamma, ltype=ltype,
                                     force_symmetry=force_symmetry)
    except Exception as e:
        print(f"  [{label}] Lattice creation failed: {e}")
        return None

    try:
        x = pyxtal()
        x.from_random(3, sg, species, numIons, lattice=pxlat, sites=sites,
                      conventional=conventional, max_count=max_count, t_factor=t_factor)
        if x.valid:
            struct = x.to_pymatgen()
            print(f"  [{label}] SUCCESS: {len(struct)} atoms, valid={x.valid}")
            return struct
        else:
            print(f"  [{label}] FAILED: valid={x.valid}")
            return None
    except Exception as e:
        print(f"  [{label}] EXCEPTION: {e}")
        return None


def main():
    from eval_pipeline import (
        load_nsg_model, load_wyckoff_model, load_transport_model,
        phase1_nsg, phase2_wyckoff, phase3_transport, verify_candidate,
        ELEMENT_LIST,
    )

    root = Path(__file__).resolve().parent
    device = "cpu"
    idx = 3  # SG=123, N=10, P-centered (no centering issue), pyxtal failed

    # Load models
    nsg_model, _ = load_nsg_model(root / "n_sg" / "checkpoints_n_sg" / "best_model.pt", device)
    wyckoff_model, _ = load_wyckoff_model(root / "wyckoff" / "checkpoints_wyckoff_ranker" / "best_model.pt", device)
    transport_model, tcfg = load_transport_model(root / "transport" / "checkpoints_transport" / "best_model.pt", device)
    num_elements = tcfg.get("num_elements", 89)

    # Load cache data
    cache_path = root / "cache" / "test_full_mattervial_pca_d40_k200_klat200_compmattervial_cache.h5"
    with h5py.File(cache_path, "r") as f:
        r_vec_raw = f["r_vector"][idx].astype(np.float32)
        if "gaussian_descriptors" in f:
            r_vec_raw = np.concatenate([r_vec_raw, f["gaussian_descriptors"][idx].astype(np.float32)])
        r_vector = torch.from_numpy(r_vec_raw).unsqueeze(0).to(device)
        lattice_params_recovered = f["lattice_params"][idx].astype(np.float32)
        pymatgen_prim_params = f["pymatgen_prim_params"][idx].astype(np.float64)
        true_n = int(f["count"][idx])
        true_sg = int(f["sg"][idx])
        true_wyckoff = f["wyckoff_hist"][idx].astype(np.float32)
        comp_hist = torch.from_numpy(f["composition_histogram"][idx].astype(np.float32)).unsqueeze(0).to(device)
        assignment_matrix = f["assignment_matrix"][idx]
        true_assignment_t = assignment_matrix.T.astype(np.float32)

    # Load real structure
    df = pd.read_parquet(root / "data" / "alex_mp_20" / "test.parquet",
                         columns=["positions", "cell", "atomic_numbers", "material_id"])
    df = df[df["atomic_numbers"].apply(len) >= 2].reset_index(drop=True)
    cell = np.vstack(df.iloc[idx]["cell"]).astype(np.float64)
    positions = np.vstack(df.iloc[idx]["positions"]).astype(np.float64)
    atomic_numbers = [int(z) for z in df.iloc[idx]["atomic_numbers"].tolist()]
    real_struct = Structure(lattice=cell, species=atomic_numbers, coords=positions,
                            coords_are_cartesian=True)

    print("=" * 70)
    print(f"DEBUG: idx={idx}, N={true_n}, SG={true_sg}")
    print("=" * 70)
    print(f"\nReal structure: {len(real_struct)} atoms")
    print(f"  Lattice (from parquet): {real_struct.lattice.parameters}")

    sga = SpacegroupAnalyzer(real_struct, symprec=0.1)
    prim = sga.get_primitive_standard_structure()
    conv = sga.get_conventional_standard_structure()
    print(f"  Primitive standard: {len(prim)} atoms, lattice={prim.lattice.parameters}")
    print(f"  Conventional standard: {len(conv)} atoms, lattice={conv.lattice.parameters}")

    print(f"\nCache lattice_params (recovered from AMD): {lattice_params_recovered}")
    print(f"Cache pymatgen_prim_params (true primitive): {pymatgen_prim_params}")

    # Run pipeline to get transport matrix
    top_n, top_sg, _ = phase1_nsg(nsg_model, r_vector, torch.from_numpy(lattice_params_recovered).unsqueeze(0).to(device), device, top_k=5)
    candidates, _, _, _ = phase2_wyckoff(wyckoff_model, r_vector,
        torch.from_numpy(lattice_params_recovered).unsqueeze(0).to(device),
        top_n, top_sg, device, top_k_wyckoff=30,
        true_n=true_n, true_sg=true_sg, true_wyckoff=true_wyckoff)
    transport_results = phase3_transport(transport_model, r_vector,
        torch.from_numpy(lattice_params_recovered).unsqueeze(0).to(device),
        comp_hist, candidates, device, batch_size=64)

    # Find true candidate
    true_cand = None
    true_tres = None
    for ci, (cand, tres) in enumerate(zip(candidates, transport_results)):
        v = verify_candidate(cand, tres, true_n, true_sg, true_wyckoff,
                             true_assignment_t, comp_hist.cpu().numpy()[0], num_elements)
        if v["n_match"] and v["sg_match"] and v["wyckoff_match"]:
            true_cand = cand
            true_tres = tres
            break

    if true_cand is None:
        print("\nNo true candidate found!")
        return

    tm = true_tres["transport_matrix"]
    wh = true_cand["wyckoff_hist"]
    sg = true_cand["sg"]

    # Print Wyckoff sites
    print(f"\nWyckoff sites (SG={sg}):")
    centering = WYCKOFF_DB.get_centering_factor(sg)
    print(f"  Centering factor: {centering}")
    for si in range(27):
        if wh[si] > 0:
            letter = IDX_TO_WYCKOFF[si]
            prim_mult = WYCKOFF_DB.get_primitive_multiplicity(sg, letter)
            conv_mult = int(round(prim_mult * centering))
            wp = WYCKOFF_DB.get_wyckoff_position(sg, letter)
            print(f"  {letter}: {int(wh[si])} orbits, prim_mult={prim_mult}, conv_mult={conv_mult}, free={wp.free_params}")

    # Build orbit specs
    orbit_specs_conv = build_orbit_specs_conventional(sg, wh, tm, num_elements)
    orbit_specs_prim = build_orbit_specs_primitive(sg, wh, tm, num_elements)

    print(f"\nOrbit specs (conventional): {len(orbit_specs_conv)} orbits, "
          f"{sum(o['multiplicity'] for o in orbit_specs_conv)} total atoms")
    for o in orbit_specs_conv:
        print(f"  {o['letter']} mult={o['multiplicity']} dom={o['dominant']}")

    print(f"\nOrbit specs (primitive): {len(orbit_specs_prim)} orbits, "
          f"{sum(o['multiplicity'] for o in orbit_specs_prim)} total atoms")
    for o in orbit_specs_prim:
        print(f"  {o['letter']} mult={o['multiplicity']} dom={o['dominant']}")

    # Build pyxtal inputs for conventional cell
    def make_pyxtal_inputs(orbit_specs):
        species_order = sorted(set(o["dominant"] for o in orbit_specs))
        species_sites = {e: [] for e in species_order}
        species_numIons = {e: 0 for e in species_order}
        for o in orbit_specs:
            e = o["dominant"]
            species_sites[e].append(f"{o['multiplicity']}{o['letter']}")
            species_numIons[e] += o["multiplicity"]
        species = species_order
        numIons = [species_numIons[e] for e in species]
        sites = [species_sites[e] for e in species]
        return species, numIons, sites

    # ─── Experiment 1: Use recovered lattice_params, conventional cell ───────
    print("\n" + "─" * 70)
    print("EXPERIMENT 1: recovered lattice_params + conventional cell (current approach)")
    print("─" * 70)
    species, numIons, sites = make_pyxtal_inputs(orbit_specs_conv)
    print(f"  species={species}, numIons={numIons}, sites={sites}")
    print(f"  lattice={lattice_params_recovered}")
    struct1 = try_pyxtal(sg, species, numIons, lattice_params_recovered, sites,
                         conventional=True, label="exp1")

    # ─── Experiment 1b: recovered lattice_params + force_symmetry=True ──────
    print("\n" + "─" * 70)
    print("EXPERIMENT 1b: recovered lattice_params + force_symmetry=True")
    print("─" * 70)
    species, numIons, sites = make_pyxtal_inputs(orbit_specs_conv)
    print(f"  species={species}, numIons={numIons}, sites={sites}")
    print(f"  lattice={lattice_params_recovered}")
    a, b, c, alpha, beta, gamma = lattice_params_recovered
    sg_obj = PMGSpaceGroup.from_int_number(sg)
    system = sg_obj.crystal_system
    ltype = "hexagonal" if system == "trigonal" else system
    pxlat_sym = PXLattice.from_para(a, b, c, alpha, beta, gamma, ltype=ltype, force_symmetry=True)
    print(f"  symmetrized lattice: a={pxlat_sym.a:.4f}, b={pxlat_sym.b:.4f}, c={pxlat_sym.c:.4f}, "
          f"alpha={np.degrees(pxlat_sym.alpha):.2f}, beta={np.degrees(pxlat_sym.beta):.2f}, "
          f"gamma={np.degrees(pxlat_sym.gamma):.2f}")
    struct1b = try_pyxtal(sg, species, numIons, lattice_params_recovered, sites,
                          conventional=True, force_symmetry=True, label="exp1b")

    # ─── Experiment 1c: recovered + force_symmetry + max_count=100 ──────────
    print("\n" + "─" * 70)
    print("EXPERIMENT 1c: recovered lattice_params + force_symmetry + max_count=100")
    print("─" * 70)
    species, numIons, sites = make_pyxtal_inputs(orbit_specs_conv)
    struct1c = try_pyxtal(sg, species, numIons, lattice_params_recovered, sites,
                          conventional=True, force_symmetry=True, max_count=100, label="exp1c")

    # ─── Experiment 1d: recovered + force_symmetry + primitive cell ─────────
    print("\n" + "─" * 70)
    print("EXPERIMENT 1d: recovered lattice_params + force_symmetry + primitive cell")
    print("─" * 70)
    species, numIons, sites = make_pyxtal_inputs(orbit_specs_prim)
    struct1d = try_pyxtal(sg, species, numIons, lattice_params_recovered, sites,
                          conventional=False, force_symmetry=True, max_count=100, label="exp1d")

    # ─── Experiment 1e: recovered + force_symmetry + relaxed tolerance ──────
    print("\n" + "─" * 70)
    print("EXPERIMENT 1e: recovered + force_symmetry + t_factor=2.0 (relaxed)")
    print("─" * 70)
    species, numIons, sites = make_pyxtal_inputs(orbit_specs_conv)
    struct1e = try_pyxtal(sg, species, numIons, lattice_params_recovered, sites,
                          conventional=True, force_symmetry=True, max_count=100,
                          t_factor=2.0, label="exp1e")

    # ─── Compare results with real structure ─────────────────────────────────
    print("\n" + "=" * 70)
    print("COMPARISON WITH REAL STRUCTURE")
    print("=" * 70)

    all_results = [("exp1", struct1), ("exp1b", struct1b), ("exp1c", struct1c),
                   ("exp1d", struct1d), ("exp1e", struct1e)]

    for label, struct in all_results:
        if struct is not None:
            print(f"\n{label}: {len(struct)} atoms, lattice={struct.lattice.parameters}")
            # StructureMatcher comparison
            try:
                from pymatgen.analysis.structure_matcher import StructureMatcher
                sm = StructureMatcher(primitive_cell=True, scale=True, attempt_supercell=True)
                match = sm.fit(struct, real_struct)
                print(f"  StructureMatcher: {match}")
                if match:
                    rmsd = sm.get_rms_dist(struct, real_struct)
                    print(f"  RMSD: {rmsd}")
            except Exception as e:
                print(f"  StructureMatcher error: {e}")

    if all(s is None for _, s in all_results):
        print("\n  All experiments failed!")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Reconstruct crystal structures from pipeline predictions and compare with ground truth.

For each test sample:
  1. Run the full prediction pipeline (N/SG → Wyckoff → Transport).
  2. Select the true Wyckoff candidate if sampled (cheating for now; in production
     we would compare AMD fingerprints of all candidates against the real structure).
  3. Reconstruct a pymatgen Structure using pyxtal (or internal fallback) from:
     space group, Wyckoff histogram, transport matrix (element assignments), lattice params.
  4. Load the real structure from the parquet file.
  5. Compare reconstructed vs real structure using:
     - AMD fingerprint distance (from XTALDIST)
     - Structure Matcher (pymatgen)
     - RMSD on matched sites
  6. Report per-sample and aggregate statistics.

Usage:
  python reconstruct_structures.py --limit 20
"""

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent / "common"))
_sys.path.insert(0, str(_Path(__file__).resolve().parent / "n_sg"))
_sys.path.insert(0, str(_Path(__file__).resolve().parent / "wyckoff"))
_sys.path.insert(0, str(_Path(__file__).resolve().parent / "transport"))

import argparse
import json
import os
import time
import signal
from pathlib import Path

os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"

import h5py
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from pymatgen.core import Structure, Lattice, Composition
from pymatgen.symmetry.groups import SpaceGroup as PMGSpaceGroup
from pymatgen.analysis.structure_matcher import StructureMatcher

from train_n_sg import NSGModel
from wyckoff_ranker import WyckoffRanker
from wyckoff_enumerator import enumerate_wyckoff_candidates
from transport_model import TransportModel
from wyckoff_database_real import get_real_wyckoff_database
from wyckoff_masks import IDX_TO_WYCKOFF
from eval_pipeline import (
    load_nsg_model, load_wyckoff_model, load_transport_model,
    phase1_nsg, phase2_wyckoff, phase3_transport, verify_candidate,
    get_site_multiplicity, ELEMENT_LIST,
)

WYCKOFF_DB = get_real_wyckoff_database()

try:
    from pyxtal import pyxtal
    from pyxtal.lattice import Lattice as PXLattice
    _PYXTAL_AVAILABLE = True
except ImportError:
    _PYXTAL_AVAILABLE = False
    print("Warning: pyxtal not available, will use internal fallback only")


# ─── Structure reconstruction ────────────────────────────────────────────────

def _build_orbit_specs(sg, wyckoff_hist, transport_matrix, num_elements=89,
                       threshold=0.05):
    """Build a list of Wyckoff orbit specs with element compositions from transport matrix.
    
    Uses CONVENTIONAL cell multiplicities (not primitive) because both pyxtal
    and the internal Wyckoff coordinate generator produce conventional cell positions.
    The wyckoff_hist uses primitive multiplicities, so we convert:
    conv_mult = prim_mult * centering_factor.
    """
    centering = WYCKOFF_DB.get_centering_factor(sg)
    orbit_specs = []
    for site_idx in range(27):
        count = int(wyckoff_hist[site_idx])
        if count <= 0:
            continue
        letter = IDX_TO_WYCKOFF[site_idx]
        prim_mult = WYCKOFF_DB.get_primitive_multiplicity(sg, letter)
        conv_mult = int(round(prim_mult * centering))

        site_dist = transport_matrix[site_idx]  # (89,)
        total = site_dist.sum()
        if total > 1e-8:
            site_frac = site_dist / total
        else:
            site_frac = site_dist

        comp = {}
        for ei in range(num_elements):
            if site_frac[ei] >= threshold:
                comp[ELEMENT_LIST[ei]] = float(site_frac[ei])
        if not comp:
            # Fallback: use argmax
            ei = int(site_dist.argmax())
            comp[ELEMENT_LIST[ei]] = 1.0
        # Normalize to sum=1.0 to avoid pymatgen occupancy errors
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


def _pyxtal_with_timeout(sg, species, numIons, lattice, sites, timeout=30):
    """Run pyxtal.from_random with a SIGALRM timeout."""
    class _TimeoutError(Exception):
        pass

    def _handler(signum, frame):
        raise _TimeoutError(f"pyxtal did not finish within {timeout}s")

    old_handler = signal.signal(signal.SIGALRM, _handler)
    signal.alarm(timeout)
    try:
        x = pyxtal()
        x.from_random(3, sg, species, numIons, lattice=lattice, sites=sites)
        return x
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)


def build_pyxtal_structure(sg, wyckoff_hist, transport_matrix, lattice_params,
                           num_elements=89, timeout=30):
    """Generate a pymatgen Structure with pyxtal using dominant elements per orbit."""
    orbit_specs = _build_orbit_specs(sg, wyckoff_hist, transport_matrix, num_elements)
    if not orbit_specs:
        return None, orbit_specs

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

    a, b, c, alpha, beta, gamma = lattice_params
    try:
        sg_obj = PMGSpaceGroup.from_int_number(sg)
        system = sg_obj.crystal_system
    except Exception:
        system = "triclinic"
    ltype = "hexagonal" if system == "trigonal" else system

    try:
        pxlat = PXLattice.from_para(a, b, c, alpha, beta, gamma, ltype=ltype)
    except Exception:
        try:
            pxlat = PXLattice.from_para(a, b, c, alpha, beta, gamma, ltype="triclinic")
        except Exception:
            return None, orbit_specs

    try:
        x = _pyxtal_with_timeout(sg, species, numIons, pxlat, sites, timeout=timeout)
    except Exception:
        return None, orbit_specs

    if x is None or not x.valid:
        return None, orbit_specs

    structure = x.to_pymatgen()

    expected_orbits = []
    for o in orbit_specs:
        expected_orbits.extend([o] * o["multiplicity"])

    if len(structure) != len(expected_orbits):
        return None, orbit_specs

    # Apply composition from transport matrix to each site
    new_species = []
    new_coords = []
    for site, o in zip(structure, expected_orbits):
        comp = dict(o["composition"])
        new_species.append(Composition(comp))
        new_coords.append(site.frac_coords)

    new_structure = Structure(structure.lattice, new_species, new_coords,
                              validate_proximity=False)
    return new_structure, orbit_specs


def build_internal_structure(sg, wyckoff_hist, transport_matrix, lattice_params,
                             num_elements=89, threshold=0.05):
    """Fallback structure builder using internal Wyckoff coordinate generator."""
    orbit_specs = _build_orbit_specs(sg, wyckoff_hist, transport_matrix, num_elements,
                                     threshold)
    if not orbit_specs:
        return None, orbit_specs

    a, b, c, alpha, beta, gamma = lattice_params
    try:
        lattice = Lattice.from_parameters(a, b, c, alpha, beta, gamma)
    except Exception:
        lattice = Lattice.cubic(5.0)

    species = []
    coords = []
    base = {"x": 0.123, "y": 0.234, "z": 0.345}

    for o in orbit_specs:
        letter = o["letter"]
        comp = o["composition"]

        wp = WYCKOFF_DB.get_wyckoff_position(sg, letter)
        if wp is None:
            continue

        pert = 0.001 * o["orbit_idx"]
        free_params = {}
        for param in wp.free_params:
            free_params[param] = (base[param] + pert) % 1.0

        site_coords = WYCKOFF_DB.get_site_coordinates(sg, letter, free_params)
        for coord in site_coords:
            site_comp = dict(comp)
            species.append(Composition(site_comp))
            coords.append(coord)

    if not species:
        return None, orbit_specs

    try:
        structure = Structure(lattice, species, coords, validate_proximity=False)
    except Exception:
        return None, orbit_specs

    return structure, orbit_specs


def reconstruct_structure(sg, wyckoff_hist, transport_matrix, lattice_params,
                          num_elements=89, use_pyxtal=True, timeout=30):
    """Reconstruct a pymatgen Structure from pipeline outputs.
    Returns (structure, orbit_specs, method)."""
    structure = None
    orbit_specs = None
    method = "none"

    if use_pyxtal and _PYXTAL_AVAILABLE:
        try:
            structure, orbit_specs = build_pyxtal_structure(
                sg, wyckoff_hist, transport_matrix, lattice_params,
                num_elements, timeout
            )
            if structure is not None:
                method = "pyxtal"
        except Exception:
            pass

    if structure is None:
        structure, orbit_specs = build_internal_structure(
            sg, wyckoff_hist, transport_matrix, lattice_params, num_elements
        )
        if structure is not None:
            method = "internal"

    return structure, orbit_specs, method


# ─── Structure comparison ────────────────────────────────────────────────────

def load_real_structure(parquet_row):
    """Load a pymatgen Structure from a parquet row."""
    cell = np.vstack(parquet_row["cell"]).astype(np.float64)
    positions = np.vstack(parquet_row["positions"]).astype(np.float64)
    atomic_numbers = [int(z) for z in parquet_row["atomic_numbers"].tolist()]
    return Structure(lattice=cell, species=atomic_numbers, coords=positions,
                     coords_are_cartesian=True)


def _to_ordered_structure(structure):
    """Convert a structure with disordered sites to an ordered one by taking the dominant element."""
    from pymatgen.core import Structure as S
    species = []
    coords = []
    for site in structure:
        comp = site.species
        if len(comp) == 1:
            species.append(list(comp.keys())[0])
        else:
            # Pick dominant element
            dominant = max(comp.items(), key=lambda x: x[1])[0]
            species.append(dominant)
        coords.append(site.frac_coords)
    return S(structure.lattice, species, coords, validate_proximity=False)


def compute_amd_distance(structure1, structure2, k=100):
    """Compute AMD fingerprint distance between two structures.
    Uses XTALDIST's AMD computation. Converts to primitive cells and ordered structures first."""
    try:
        from xtaldist.representation import structure_to_rep_late_fusion
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    except ImportError:
        return None

    try:
        # Convert disordered sites to dominant element (XTALDIST needs ordered structures)
        s1 = _to_ordered_structure(structure1)
        s2 = _to_ordered_structure(structure2)

        # Convert to primitive cells for fair comparison
        try:
            sga1 = SpacegroupAnalyzer(s1, symprec=0.1)
            s1 = sga1.get_primitive_standard_structure()
        except Exception:
            pass
        try:
            sga2 = SpacegroupAnalyzer(s2, symprec=0.1)
            s2 = sga2.get_primitive_standard_structure()
        except Exception:
            pass

        rep1 = structure_to_rep_late_fusion(s1, k=k, with_metadata=False)
        rep2 = structure_to_rep_late_fusion(s2, k=k, with_metadata=False)
        amd1 = np.array(rep1.geo_shape[:k])
        amd2 = np.array(rep2.geo_shape[:k])
        return float(np.linalg.norm(amd1 - amd2))
    except Exception:
        return None


def compare_structures(pred_struct, true_struct, k_amd=100):
    """Compare predicted and true structures.
    Returns dict with comparison metrics."""
    result = {
        "structure_match": False,
        "rmsd": None,
        "max_dist": None,
        "amd_distance": None,
        "n_atoms_pred": len(pred_struct),
        "n_atoms_true": len(true_struct),
    }

    # StructureMatcher (handles permutations, cell scaling, etc.)
    # Use primitive_cell=True to compare conventional vs primitive cells
    # Convert to ordered structures first (SM doesn't handle disordered sites well)
    try:
        pred_ordered = _to_ordered_structure(pred_struct)
        sm = StructureMatcher(primitive_cell=True, scale=True,
                              attempt_supercell=True, comparator=None)
        match = sm.fit(pred_ordered, true_struct)
        result["structure_match"] = bool(match)
        if match:
            try:
                rmsd = sm.get_rms_dist(pred_ordered, true_struct)
                if rmsd is not None:
                    result["rmsd"] = float(rmsd[0])
            except Exception:
                pass
    except Exception:
        pass

    # AMD fingerprint distance
    amd_dist = compute_amd_distance(pred_struct, true_struct, k=k_amd)
    if amd_dist is not None:
        result["amd_distance"] = float(amd_dist)

    return result


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Reconstruct structures from pipeline predictions and compare with ground truth")
    root = Path(__file__).resolve().parent
    parser.add_argument("--nsg_checkpoint", type=Path,
                        default=root / "n_sg" / "checkpoints_n_sg" / "best_model.pt")
    parser.add_argument("--wyckoff_checkpoint", type=Path,
                        default=root / "wyckoff" / "checkpoints_wyckoff_ranker" / "best_model.pt")
    parser.add_argument("--transport_checkpoint", type=Path,
                        default=root / "transport" / "checkpoints_transport" / "best_model.pt")
    parser.add_argument("--test_cache", type=Path,
                        default=root / "cache" / "test_full_mattervial_pca_d40_k200_klat200_compmattervial_cache.h5")
    parser.add_argument("--test_parquet", type=Path,
                        default=root / "data" / "alex_mp_20" / "test.parquet")
    parser.add_argument("--top_n", type=int, default=5)
    parser.add_argument("--top_sg", type=int, default=5)
    parser.add_argument("--top_wyckoff", type=int, default=30)
    parser.add_argument("--max_candidates", type=int, default=50000)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--transport_batch_size", type=int, default=64)
    parser.add_argument("--limit", type=int, default=20, help="Number of structures to process")
    parser.add_argument("--pyxtal_timeout", type=int, default=30)
    parser.add_argument("--k_amd", type=int, default=100, help="k for AMD fingerprint comparison")
    parser.add_argument("--save_dir", type=Path, default=root / "reconstruction_results")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    print("=" * 70)
    print("STRUCTURE RECONSTRUCTION FROM PIPELINE PREDICTIONS")
    print("=" * 70)
    print(f"Device: {args.device}")
    print(f"Limit: {args.limit} structures")
    print(f"Top-N: {args.top_n}, Top-SG: {args.top_sg}, Top-Wyckoff: {args.top_wyckoff}")
    print(f"Pyxtal timeout: {args.pyxtal_timeout}s")
    print(f"AMD k: {args.k_amd}")

    # Load models
    print("\nLoading models...")
    nsg_model, nsg_config = load_nsg_model(args.nsg_checkpoint, args.device)
    wyckoff_model, wyckoff_config = load_wyckoff_model(args.wyckoff_checkpoint, args.device)
    transport_model, transport_config = load_transport_model(args.transport_checkpoint, args.device)
    num_elements = transport_config.get("num_elements", 89)

    # Load cache
    print(f"\nLoading cache: {args.test_cache}")
    with h5py.File(args.test_cache, "r") as f:
        n_total = f["r_vector"].shape[0]
        n_valid = min(args.limit, n_total)
        print(f"  Total samples in cache: {n_total}, using: {n_valid}")

    # Load parquet for real structures (same filtering as eval_pipeline)
    print(f"Loading parquet: {args.test_parquet}")
    df = pd.read_parquet(args.test_parquet,
                         columns=["positions", "cell", "atomic_numbers", "material_id"])
    df = df[df["atomic_numbers"].apply(len) >= 2].reset_index(drop=True)
    print(f"  Parquet rows after filtering: {len(df)}")

    # Output dir
    args.save_dir.mkdir(parents=True, exist_ok=True)

    # Process each sample
    results = []
    t_start = time.time()

    for idx in tqdm(range(n_valid), desc="Reconstructing"):
        # Load cached features
        with h5py.File(args.test_cache, "r") as f:
            r_vec_raw = f["r_vector"][idx].astype(np.float32)
            # Append gaussian descriptors if present (model expects them)
            if "gaussian_descriptors" in f:
                gauss = f["gaussian_descriptors"][idx].astype(np.float32)
                r_vec_raw = np.concatenate([r_vec_raw, gauss])
            r_vector = torch.from_numpy(r_vec_raw).unsqueeze(0).to(args.device)
            lattice_params = torch.from_numpy(f["lattice_params"][idx].astype(np.float32)).unsqueeze(0).to(args.device)
            true_n = int(f["count"][idx])
            true_sg = int(f["sg"][idx])
            true_wyckoff = f["wyckoff_hist"][idx].astype(np.float32)
            comp_hist = torch.from_numpy(f["composition_histogram"][idx].astype(np.float32)).unsqueeze(0).to(args.device)
            assignment_matrix = f["assignment_matrix"][idx]  # (89, 27)
            true_assignment_t = assignment_matrix.T.astype(np.float32)  # (27, 89)

        material_id = str(df.iloc[idx].get("material_id", f"idx_{idx}"))

        # Phase 1: N/SG prediction
        top_n, top_sg, nsg_outputs = phase1_nsg(
            nsg_model, r_vector, lattice_params, args.device, top_k=args.top_n)

        # Phase 2: Wyckoff ranking
        candidates, pair_stats, true_wyckoff_full_rank, true_wyckoff_full_num_cands = \
            phase2_wyckoff(
                wyckoff_model, r_vector, lattice_params,
                top_n, top_sg, args.device,
                top_k_wyckoff=args.top_wyckoff,
                max_candidates=args.max_candidates, timeout=args.timeout,
                true_n=true_n, true_sg=true_sg, true_wyckoff=true_wyckoff,
            )

        # Phase 3: Transport
        transport_results = phase3_transport(
            transport_model, r_vector, lattice_params, comp_hist,
            candidates, args.device, batch_size=args.transport_batch_size)

        # Phase 4: Find the true Wyckoff candidate
        true_candidate_ci = -1
        true_candidate_verification = None
        for ci, (cand, tres) in enumerate(zip(candidates, transport_results)):
            v = verify_candidate(
                cand, tres, true_n, true_sg, true_wyckoff,
                true_assignment_t, comp_hist.cpu().numpy()[0], num_elements)
            if v["n_match"] and v["sg_match"] and v["wyckoff_match"]:
                true_candidate_ci = ci
                true_candidate_verification = v
                break

        # Select candidate for reconstruction
        if true_candidate_ci >= 0:
            eval_ci = true_candidate_ci
            eval_source = "true_wyckoff"
        elif len(candidates) > 0:
            eval_ci = max(range(len(candidates)), key=lambda i: candidates[i]["score"])
            eval_source = "best_score"
        else:
            eval_ci = -1
            eval_source = "none"

        if eval_ci < 0:
            results.append({
                "idx": idx, "material_id": material_id,
                "true_n": true_n, "true_sg": true_sg,
                "eval_source": eval_source,
                "reconstruction_method": "none",
                "error": "No candidates generated",
            })
            continue

        best_cand = candidates[eval_ci]
        best_tres = transport_results[eval_ci]
        transport_matrix = best_tres["transport_matrix"]  # (27, 89)
        wyckoff_hist = best_cand["wyckoff_hist"]
        pred_sg = best_cand["sg"]
        pred_n = best_cand["n"]
        lattice_params_np = lattice_params.cpu().numpy()[0]

        # Reconstruct structure
        pred_struct, orbit_specs, method = reconstruct_structure(
            pred_sg, wyckoff_hist, transport_matrix, lattice_params_np,
            num_elements=num_elements, use_pyxtal=True, timeout=args.pyxtal_timeout)

        if pred_struct is None:
            results.append({
                "idx": idx, "material_id": material_id,
                "true_n": true_n, "true_sg": true_sg,
                "pred_n": pred_n, "pred_sg": pred_sg,
                "eval_source": eval_source,
                "reconstruction_method": "failed",
                "error": "Structure reconstruction failed",
            })
            continue

        # Load real structure
        real_struct = load_real_structure(df.iloc[idx])

        # Compare
        comparison = compare_structures(pred_struct, real_struct, k_amd=args.k_amd)

        # Get verification stats
        v = true_candidate_verification if eval_source == "true_wyckoff" else \
            verify_candidate(best_cand, best_tres, true_n, true_sg, true_wyckoff,
                             true_assignment_t, comp_hist.cpu().numpy()[0], num_elements)

        result = {
            "idx": idx,
            "material_id": material_id,
            "true_n": true_n,
            "true_sg": true_sg,
            "pred_n": pred_n,
            "pred_sg": pred_sg,
            "eval_source": eval_source,
            "wyckoff_match": v["wyckoff_match"],
            "transport_site_acc": v["transport_site_acc"],
            "composition_match": v["composition_match"],
            "full_match": v["full_match"],
            "reconstruction_method": method,
            "n_atoms_pred": comparison["n_atoms_pred"],
            "n_atoms_true": comparison["n_atoms_true"],
            "structure_match": comparison["structure_match"],
            "rmsd": comparison["rmsd"],
            "amd_distance": comparison["amd_distance"],
        }
        results.append(result)

        # Print per-sample result
        print(f"\n{'─' * 70}")
        print(f"Sample idx={idx}: {material_id}")
        print(f"  True: N={true_n}, SG={true_sg}")
        print(f"  Pred: N={pred_n}, SG={pred_sg}, source={eval_source}")
        print(f"  Wyckoff match: {v['wyckoff_match']}, Transport acc: {v['transport_site_acc']:.3f}")
        print(f"  Reconstruction: {method} ({comparison['n_atoms_pred']} atoms)")
        print(f"  Structure match: {comparison['structure_match']}")
        if comparison["rmsd"] is not None:
            print(f"  RMSD: {comparison['rmsd']:.4f}")
        if comparison["amd_distance"] is not None:
            print(f"  AMD distance: {comparison['amd_distance']:.4f}")

    elapsed = time.time() - t_start

    # ─── Summary ─────────────────────────────────────────────────────────────
    print(f"\n{'=' * 70}")
    print("RECONSTRUCTION SUMMARY")
    print(f"{'=' * 70}")
    print(f"Samples processed: {len(results)}")
    print(f"Elapsed: {elapsed:.1f}s ({elapsed/len(results):.2f}s/sample)")

    n_reconstructed = sum(1 for r in results if r.get("reconstruction_method", "none") not in ("none", "failed"))
    n_true_wyckoff = sum(1 for r in results if r.get("eval_source") == "true_wyckoff")
    n_structure_match = sum(1 for r in results if r.get("structure_match", False))
    n_wyckoff_match = sum(1 for r in results if r.get("wyckoff_match", False))

    print(f"\n  True Wyckoff found:     {n_true_wyckoff}/{len(results)}")
    print(f"  Wyckoff match:          {n_wyckoff_match}/{len(results)}")
    print(f"  Successfully reconstructed: {n_reconstructed}/{len(results)}")
    print(f"  Structure match (SM):   {n_structure_match}/{len(results)}")

    # AMD distance stats
    amd_dists = [r["amd_distance"] for r in results if r.get("amd_distance") is not None]
    if amd_dists:
        print(f"\n  AMD distance: mean={np.mean(amd_dists):.4f}, "
              f"median={np.median(amd_dists):.4f}, "
              f"min={np.min(amd_dists):.4f}, max={np.max(amd_dists):.4f}")

    # RMSD stats
    rmsds = [r["rmsd"] for r in results if r.get("rmsd") is not None]
    if rmsds:
        print(f"  RMSD (matched): mean={np.mean(rmsds):.4f}, "
              f"median={np.median(rmsds):.4f}, "
              f"min={np.min(rmsds):.4f}, max={np.max(rmsds):.4f}")

    # Reconstruction method breakdown
    methods = {}
    for r in results:
        m = r.get("reconstruction_method", "none")
        methods[m] = methods.get(m, 0) + 1
    print(f"\n  Reconstruction methods: {methods}")

    # Save results to JSON
    output_json = args.save_dir / "reconstruction_results.json"
    with open(output_json, "w") as f:
        json.dump({
            "config": {
                "top_n": args.top_n,
                "top_sg": args.top_sg,
                "top_wyckoff": args.top_wyckoff,
                "limit": args.limit,
                "pyxtal_timeout": args.pyxtal_timeout,
                "k_amd": args.k_amd,
            },
            "summary": {
                "n_samples": len(results),
                "n_true_wyckoff": n_true_wyckoff,
                "n_wyckoff_match": n_wyckoff_match,
                "n_reconstructed": n_reconstructed,
                "n_structure_match": n_structure_match,
                "amd_mean": float(np.mean(amd_dists)) if amd_dists else None,
                "amd_median": float(np.median(amd_dists)) if amd_dists else None,
                "rmsd_mean": float(np.mean(rmsds)) if rmsds else None,
                "rmsd_median": float(np.median(rmsds)) if rmsds else None,
                "elapsed_seconds": elapsed,
            },
            "results": results,
        }, f, indent=2)
    print(f"\nResults saved to: {output_json}")


if __name__ == "__main__":
    main()

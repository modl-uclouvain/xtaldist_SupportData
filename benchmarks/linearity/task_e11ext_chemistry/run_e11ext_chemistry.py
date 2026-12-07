#!/usr/bin/env python3
"""
E11ext: chemistry-path (Pettifor substitution) linearity delta(x).

Single-DOF path: species (fractional occupancy) only -- lattice AND
coordinates are exactly fixed at the parent's values throughout the sweep
(this is the key fix relative to the old E11, which let the lattice vary
via Vegard's law and thereby contaminated the geo_shape/lat_shape blocks
even though "only chemistry" was supposed to change).

x=0 -> parent element, x=1 -> element at Pettifor distance d on the
modified Pettifor scale (Glawe et al. 2016), 0<x<1 -> fractional occupancy.

scope="single_element": only the sites of ONE element type are
substituted (n_sub_sites is controlled and logged).
scope="all_elements": every element in the structure is substituted
simultaneously (composite/uncontrolled variant, kept for comparison).

Hard-zero expectation: delta_geo_shape = 0, delta_lat_shape = 0,
delta_lc_geo = 0, delta_lc_lat = 0 at every x (nothing geometric changes).
delta_composition must be exactly linear (it's a weighted embedding sum).

Usage:
    python run_e11ext_chemistry.py \
        [--paths-csv ../results/e11ext_chemistry_paths.csv] \
        [--checkpoint-dir results/] [--resume] \
        [--k 40] [--max-paths 100000] [--n-jobs 8]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent.parent / "xtaldist-dev" / "src"
sys.path.insert(0, str(_SRC))
sys.path.insert(0, str(_HERE.parent.parent))      # xtaldist_experiments/
sys.path.insert(0, str(_HERE.parent))             # E_linearity/ for common.*

from common.single_dof_runner import run_single_dof_experiment  # noqa: E402
from common.path_generators import chemistry_path  # noqa: E402
from common.pettifor_scale import nearest_valid_substitute  # noqa: E402


def make_build_fn(path: dict):
    d = int(path["pettifor_distance"])
    scope = path.get("scope", "single_element")
    primary_element = path.get("primary_element", "") or None

    def build_fn(parent, x):
        elements = sorted({str(list(site.species.keys())[0]) for site in parent})
        sub_map = {}
        for el in elements:
            if scope == "single_element" and el != primary_element:
                continue
            target = nearest_valid_substitute(el, d)
            if target is None or target == el:
                continue
            sub_map[el] = target
        if not sub_map:
            return None

        if scope == "single_element":
            site_mask = np.array(
                [str(list(site.species.keys())[0]) == primary_element
                 for site in parent], dtype=bool)
        else:
            site_mask = None

        return chemistry_path(parent, sub_map, x, site_mask)

    return build_fn


def main():
    parser = argparse.ArgumentParser(description="E11ext: chemistry-path linearity")
    parser.add_argument("--paths-csv", type=str,
                        default="../results/e11ext_chemistry_paths.csv")
    parser.add_argument("--checkpoint-dir", type=str, default="results")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--k", type=int, default=40)
    parser.add_argument("--max-paths", type=int, default=100000)
    parser.add_argument("--n-jobs", type=int, default=1,
                        help="Parallel workers (match --cpus-per-task in Slurm)")
    parser.add_argument("--per-rep-timeout", type=int, default=30,
                        help="Seconds allowed per representation computation")
    parser.add_argument("--representation", type=str, default="late_fusion",
                        choices=["late_fusion", "early_fusion", "matrix_fingerprint",
                                 "geometric_amd",
                                 "soap", "soap_geo", "soap_mu1nu1", "soap_mu2",
                                 "soap_mu2_z", "soap_crossover",
                                 "coulomb_matrix", "coulomb_matrix_sorted",
                                 "random", "roost_mpgap",
                                 "roost_oqmd", "orb"],
                        help="Representation plug-in (baselines write to a "
                             "separate results CSV)")
    parser.add_argument("--embedding", type=str, default="MATTERVIAL",
                        choices=["MATTERVIAL", "SUBSTITUTION", "PETTIFOR",
                                 "MATTERVIAL_PCA", "SUBSTITUTION_PCA"],
                        help="Chemical embedding for the chem/composition blocks")
    parser.add_argument("--pca-dim", type=int, default=None,
                        help="PCA dimension for *_PCA embeddings (None = full)")
    parser.add_argument("--embedding-composition", type=str, default=None,
                        choices=["MATTERVIAL", "MATTERVIAL_PCA", "MATTERVIAL_NMF",
                                 "SUBSTITUTION", "SUBSTITUTION_PCA", "PETTIFOR"],
                        help="Separate embedding for composition block (default: same as --embedding)")
    parser.add_argument("--nmf-dim", type=int, default=None,
                        help="NMF dimension for *_NMF composition embeddings")
    parser.add_argument("--chem-sort", action="store_true",
                        help="Sort chemical AMD by embedding distance")
    parser.add_argument("--chem-sort-unit-cell", action="store_true",
                        help="Deprecated alias for --chem-sort-fixed-cell")
    parser.add_argument("--chem-sort-fixed-cell", action="store_true",
                        help="Use geometry-invariant fixed-cell chemical AMD "
                             "(confines neighbour search to the given cell)")
    parser.add_argument("--output-suffix", type=str, default=None,
                        help="Override the results CSV suffix; if None, it is "
                             "auto-generated from --embedding/--pca-dim/--chem-sort")
    args = parser.parse_args()

    rep_kwargs = {
        "embedding": args.embedding,
        "chem_sort_by_embedding": args.chem_sort,
        "chem_sort_fixed_cell": args.chem_sort_fixed_cell or args.chem_sort_unit_cell,
    }
    if args.pca_dim is not None:
        rep_kwargs["pca_dim"] = args.pca_dim
    if args.embedding_composition is not None:
        rep_kwargs["embedding_composition"] = args.embedding_composition
    if args.nmf_dim is not None:
        rep_kwargs["nmf_dim"] = args.nmf_dim

    if args.output_suffix is not None:
        output_suffix = args.output_suffix
    else:
        parts = []
        base = args.embedding.replace("_PCA", "").lower()
        if args.embedding.endswith("_PCA"):
            parts.append(base)
            parts.append(f"pca{args.pca_dim}")
        elif args.embedding != "MATTERVIAL":
            parts.append(base)
        if args.chem_sort:
            parts.append("chemsort")
        if args.chem_sort_fixed_cell or args.chem_sort_unit_cell:
            parts.append("csfc")
        output_suffix = "_" + "_".join(parts) if parts else ""

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    run_single_dof_experiment(
        task="e11ext_chemistry",
        paths_csv=args.paths_csv,
        ckpt_dir=args.checkpoint_dir,
        build_fn_maker=lambda path: make_build_fn(path),
        k=args.k,
        max_paths=args.max_paths,
        resume=args.resume,
        n_jobs=args.n_jobs,
        per_rep_timeout=args.per_rep_timeout,
        representation=args.representation,
        rep_kwargs=rep_kwargs,
        output_suffix=output_suffix,
    )


if __name__ == "__main__":
    main()

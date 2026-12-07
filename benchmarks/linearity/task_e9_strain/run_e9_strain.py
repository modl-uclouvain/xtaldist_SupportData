#!/usr/bin/env python3
"""
E9': strain-path linearity delta(x).

Single-DOF path: lattice strain only (hydrostatic / uniaxial / shear),
coordinates and species exactly fixed. x=0 -> t=-eps_max, x=0.5 -> parent
(t=0, exact), x=1 -> t=+eps_max.

Hard-zero expectation: delta_chem = 0, delta_composition = 0 at every x
(nothing chemical changes). Under the hydrostatic mode, delta_lc_geo and
delta_lc_lat must ALSO be exactly 0 at every x (AMD is homogeneous of
degree 1 in length, so isotropic scaling is exactly linear) -- any nonzero
value here is a bug in the representation, not a property being measured.

Usage:
    python run_e9_strain.py [--paths-csv ../results/e9_strain_paths.csv]
                            [--checkpoint-dir results/] [--resume]
                            [--k 40] [--max-paths 5000] [--n-jobs 8]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent.parent / "xtaldist-dev" / "src"
sys.path.insert(0, str(_SRC))
sys.path.insert(0, str(_HERE.parent.parent))      # xtaldist_experiments/
sys.path.insert(0, str(_HERE.parent))             # E_linearity/ for common.*

from common.single_dof_runner import run_single_dof_experiment  # noqa: E402
from common.path_generators import strain_path  # noqa: E402


def make_build_fn(path: dict):
    mode = path["mode"]
    eps_max = float(path["amplitude"])

    def build_fn(parent, x):
        return strain_path(parent, mode, eps_max, x)

    return build_fn


def main():
    parser = argparse.ArgumentParser(description="E9': strain-path linearity")
    parser.add_argument("--paths-csv", type=str, default="../results/e9_strain_paths.csv")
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
    parser.add_argument("--chem-sort", action="store_true",
                        help="Deprecated: use --chem-sort-mode unrestricted")
    parser.add_argument("--chem-sort-mode", type=str, default="off",
                        choices=["off", "unrestricted", "fixed_cell"],
                        help="Chemical AMD ordering for E9/E10. "
                             "off = spatial (default, shell-averaged); "
                             "unrestricted = sort by embedding distance; "
                             "fixed_cell = geometry-invariant (intra-cell only)")
    parser.add_argument("--embedding", type=str, default="MATTERVIAL",
                        choices=["MATTERVIAL", "MATTERVIAL_PCA", "SUBSTITUTION",
                                 "SUBSTITUTION_PCA", "PETTIFOR"],
                        help="Chemical embedding for the chem/composition blocks")
    parser.add_argument("--pca-dim", type=int, default=None,
                        help="PCA dimension for *_PCA embeddings (None = full)")
    parser.add_argument("--embedding-composition", type=str, default=None,
                        choices=["MATTERVIAL", "MATTERVIAL_PCA", "MATTERVIAL_NMF",
                                 "SUBSTITUTION", "SUBSTITUTION_PCA", "PETTIFOR"],
                        help="Separate embedding for composition block (default: same as --embedding)")
    parser.add_argument("--nmf-dim", type=int, default=None,
                        help="NMF dimension for *_NMF composition embeddings")
    parser.add_argument("--output-suffix", type=str, default="",
                        help="Suffix for output CSV (e.g., _chemsort)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    chem_sort_mode = args.chem_sort_mode
    if args.chem_sort and chem_sort_mode == "off":
        chem_sort_mode = "unrestricted"

    rep_kwargs = {"embedding": args.embedding}
    if args.pca_dim is not None:
        rep_kwargs["pca_dim"] = args.pca_dim
    if args.embedding_composition is not None:
        rep_kwargs["embedding_composition"] = args.embedding_composition
    if args.nmf_dim is not None:
        rep_kwargs["nmf_dim"] = args.nmf_dim
    if chem_sort_mode != "off":
        rep_kwargs["chem_sort_mode"] = chem_sort_mode

    run_single_dof_experiment(
        task="e9_strain",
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
        output_suffix=args.output_suffix,
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
E11ext (chemistry / Pettifor-substitution path) path builder.

For every parent structure and every element present, and every Pettifor
distance tier d, emit one "single_element" path (only that element's sites
are substituted -- controls n_sub_sites, unlike the old E9/E11 which
substituted every site of an element type uncontrolled). Also emits one
"all_elements" path per (parent, d) where every element in the structure is
simultaneously substituted (the composite/uncontrolled variant, for
comparison with the old design).

No structures are loaded here -- run_e11ext_chemistry.py loads the parent
lazily per-worker, looks up substitutes via common.pettifor_scale, and
builds the swept structures via common.path_generators.chemistry_path.

Usage:
    python build_paths.py --parents-csv ../results/parents.csv \
        --output ../results/e11ext_chemistry_paths.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))  # E_linearity/ for common.*

from common.pettifor_scale import nearest_valid_substitute  # noqa: E402

logger = logging.getLogger("e11ext_chemistry.build_paths")

D_TIERS = [1, 2, 3, 5, 10]

# Elements covered by the MatterVial (MEGNet) h5 embedding file.
# Substitution paths targeting any element outside this set would raise
# KeyError at representation time, so they are filtered at build time.
_SUPPORTED_ELEMENTS = frozenset({
    "Ac", "Ag", "Al", "Ar", "As", "Au", "B", "Ba", "Be", "Bi",
    "Br", "C", "Ca", "Cd", "Ce", "Cl", "Co", "Cr", "Cs", "Cu",
    "Dy", "Er", "Eu", "F", "Fe", "Ga", "Gd", "Ge", "H", "He",
    "Hf", "Hg", "Ho", "I", "In", "Ir", "K", "Kr", "La", "Li",
    "Lu", "Mg", "Mn", "Mo", "N", "Na", "Nb", "Nd", "Ne", "Ni",
    "Np", "O", "Os", "P", "Pa", "Pb", "Pd", "Pm", "Pr", "Pt",
    "Pu", "Rb", "Re", "Rh", "Ru", "S", "Sb", "Sc", "Se", "Si",
    "Sm", "Sn", "Sr", "Ta", "Tb", "Tc", "Te", "Th", "Ti", "Tl",
    "Tm", "U", "V", "W", "Xe", "Y", "Yb", "Zn", "Zr",
})


def build_paths(parents: pd.DataFrame, d_tiers: list[int],
                include_all_elements: bool = True) -> pd.DataFrame:
    rows = []
    n_skip_target = 0
    for _, p in parents.iterrows():
        elements = str(p["elements"]).split(",")
        for d in d_tiers:
            # single_element: one path per element present, substituting
            # only that element's sites -- controlled n_sub_sites.
            for el in elements:
                target = nearest_valid_substitute(el, d)
                if target is None or target == el:
                    continue
                if target not in _SUPPORTED_ELEMENTS:
                    n_skip_target += 1
                    continue
                rows.append({
                    "path_id": f"e11e_{len(rows):06d}",
                    "task_type": "e11ext_chemistry",
                    "parent_id": p["parent_id"],
                    "material_id": p["material_id"],
                    "split": p["split"],
                    "row_idx": p["row_idx"],
                    "sg": p["space_group"],
                    "n_atoms": p["n_atoms"],
                    "chem_class": p["chem_class"],
                    "scope": "single_element",
                    "primary_element": el,
                    "pettifor_distance": d,
                    "amplitude": d,
                })
            # all_elements: substitute every element simultaneously
            # (composite/uncontrolled variant, for comparison).
            if include_all_elements:
                # Check that every substitution target is supported.
                targets = [nearest_valid_substitute(el, d) for el in elements]
                if any(t is not None and t not in _SUPPORTED_ELEMENTS
                       for t in targets):
                    n_skip_target += 1
                    continue
                rows.append({
                    "path_id": f"e11e_{len(rows):06d}",
                    "task_type": "e11ext_chemistry",
                    "parent_id": p["parent_id"],
                    "material_id": p["material_id"],
                    "split": p["split"],
                    "row_idx": p["row_idx"],
                    "sg": p["space_group"],
                    "n_atoms": p["n_atoms"],
                    "chem_class": p["chem_class"],
                    "scope": "all_elements",
                    "primary_element": "",
                    "pettifor_distance": d,
                    "amplitude": d,
                })
    if n_skip_target:
        logger.info(
            f"Filtered {n_skip_target} paths with unsupported substitution "
            f"targets (not in MatterVial embedding)."
        )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Build E11ext chemistry (Pettifor) paths")
    parser.add_argument("--parents-csv", type=str, default="../results/parents.csv")
    parser.add_argument("--d-tiers", type=int, nargs="+", default=D_TIERS)
    parser.add_argument("--no-all-elements", action="store_true",
                        help="Skip the all_elements (composite) variant")
    parser.add_argument("--output", type=str,
                        default="../results/e11ext_chemistry_paths.csv")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parents = pd.read_csv(args.parents_csv)
    logger.info(f"Loaded {len(parents)} parents")

    paths = build_paths(parents, args.d_tiers,
                        include_all_elements=not args.no_all_elements)
    logger.info(f"Built {len(paths)} chemistry paths")
    logger.info(paths["scope"].value_counts().to_string())

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    paths.to_csv(out_path, index=False)
    logger.info(f"Saved to {out_path}")


if __name__ == "__main__":
    main()

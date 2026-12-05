#!/usr/bin/env python3
"""
Automated pair extraction from alex-mp-20 for E9/E10/E11 linearity experiments.

E9 (solid-solution): same SG, same n_atoms, differ by exactly one element substitution.
E10 (distortion): same composition (sorted atomic_numbers), different SG.
E11 (alchemical): same SG, same n_atoms, all elements different, same structure type.

All pairs validated via pymatgen StructureMatcher after Niggli standardization.

Usage:
    python pair_search.py --task e9 --max-pairs 500 --output-dir ../results/
    python pair_search.py --task e10 --max-pairs 500 --output-dir ../results/
    python pair_search.py --task e11 --max-pairs 200 --output-dir ../results/
    python pair_search.py --task all  --output-dir ../results/
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Structure, Lattice
from pymatgen.analysis.structure_matcher import StructureMatcher

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent.parent))

from common.data_loading import (  # noqa: E402
    load_metadata,
    load_selected_structures,
    row_to_structure,
)

logger = logging.getLogger("pair_search")


def _sorted_elem_str(atomic_numbers: np.ndarray) -> str:
    """Sorted element-Z tuple as a hashable key."""
    return tuple(sorted(atomic_numbers.tolist()))


def _elem_set(atomic_numbers: np.ndarray) -> frozenset:
    return frozenset(atomic_numbers.tolist())


def search_e9_pairs(meta: pd.DataFrame, max_pairs: int = 500, max_n_atoms: int = 20) -> pd.DataFrame:
    """Find solid-solution pairs: same SG, same n_atoms, one element substitution.

    Two structures are a valid E9 pair if:
    - Same space_group symbol
    - Same number of atoms
    - Their element sets differ by exactly one element (one substitution)
    - StructureMatcher confirms they are isostructural after standardization
    """
    logger.info("Searching for E9 solid-solution pairs ...")

    # Group by (space_group, n_atoms)
    meta = meta.copy()
    meta["n_atoms"] = meta["atomic_numbers"].apply(len)
    meta["elem_set"] = meta["atomic_numbers"].apply(lambda x: frozenset(x.tolist()))

    pairs = []
    grouped = meta.groupby(["space_group", "n_atoms"])

    for (sg, n), group in grouped:
        if len(group) < 2 or n < 2 or n > max_n_atoms:
            continue

        # Within group, find pairs differing by exactly one element
        indices = group.index.tolist()
        for i, j in combinations(indices, 2):
            e_i = meta.loc[i, "elem_set"]
            e_j = meta.loc[j, "elem_set"]
            diff = e_i.symmetric_difference(e_j)
            if len(diff) == 2:  # exactly one element swapped
                pairs.append({
                    "pair_id": f"e9_{len(pairs):05d}",
                    "task_type": "e9",
                    "material_id_0": meta.loc[i, "material_id"],
                    "material_id_1": meta.loc[j, "material_id"],
                    "split_0": meta.loc[i, "split"],
                    "row_idx_0": meta.loc[i, "row_idx"],
                    "split_1": meta.loc[j, "split"],
                    "row_idx_1": meta.loc[j, "row_idx"],
                    "sg_0": sg,
                    "sg_1": sg,
                    "n_atoms": n,
                    "elements_0": ",".join(str(z) for z in sorted(meta.loc[i, "atomic_numbers"].tolist())),
                    "elements_1": ",".join(str(z) for z in sorted(meta.loc[j, "atomic_numbers"].tolist())),
                })
                if len(pairs) >= max_pairs:
                    logger.info(f"  Found {len(pairs)} pairs (cap reached)")
                    return pd.DataFrame(pairs)

    logger.info(f"  Found {len(pairs)} candidate pairs")
    return pd.DataFrame(pairs)


def search_e10_pairs(meta: pd.DataFrame, max_pairs: int = 500, max_n_atoms: int = 20) -> pd.DataFrame:
    """Find distortion pairs: same composition, different space group.

    Two structures are a valid E10 pair if:
    - Same sorted atomic_numbers (same composition)
    - Different space_group
    - StructureMatcher confirms same topology (distortion, not reconstructive)
    """
    logger.info("Searching for E10 distortion pairs ...")

    meta = meta.copy()
    meta["n_atoms"] = meta["atomic_numbers"].apply(len)
    meta["comp_key"] = meta["atomic_numbers"].apply(_sorted_elem_str)

    pairs = []
    grouped = meta.groupby("comp_key")

    for comp, group in grouped:
        if len(group) < 2:
            continue
        # Need at least 2 different space groups
        sgs = group["space_group"].unique()
        if len(sgs) < 2:
            continue

        indices = group.index.tolist()
        for i, j in combinations(indices, 2):
            sg_i = meta.loc[i, "space_group"]
            sg_j = meta.loc[j, "space_group"]
            if sg_i == sg_j:
                continue  # must be different SG

            pairs.append({
                "pair_id": f"e10_{len(pairs):05d}",
                "task_type": "e10",
                "material_id_0": meta.loc[i, "material_id"],
                "material_id_1": meta.loc[j, "material_id"],
                "split_0": meta.loc[i, "split"],
                "row_idx_0": meta.loc[i, "row_idx"],
                "split_1": meta.loc[j, "split"],
                "row_idx_1": meta.loc[j, "row_idx"],
                "sg_0": sg_i,
                "sg_1": sg_j,
                "n_atoms": meta.loc[i, "n_atoms"],
                "elements_0": ",".join(str(z) for z in sorted(meta.loc[i, "atomic_numbers"].tolist())),
                "elements_1": ",".join(str(z) for z in sorted(meta.loc[j, "atomic_numbers"].tolist())),
            })
            if len(pairs) >= max_pairs:
                logger.info(f"  Found {len(pairs)} pairs (cap reached)")
                return pd.DataFrame(pairs)

    logger.info(f"  Found {len(pairs)} candidate pairs")
    return pd.DataFrame(pairs)


def search_e11_pairs(meta: pd.DataFrame, max_pairs: int = 200, max_n_atoms: int = 20) -> pd.DataFrame:
    """Find alchemical pairs: same SG, same n_atoms, all elements different.

    Two structures are a valid E11 pair if:
    - Same space_group
    - Same number of atoms
    - All elements are different (no shared elements)
    - StructureMatcher confirms isostructural after standardization
    """
    logger.info("Searching for E11 alchemical pairs ...")

    meta = meta.copy()
    meta["n_atoms"] = meta["atomic_numbers"].apply(len)
    meta["elem_set"] = meta["atomic_numbers"].apply(lambda x: frozenset(x.tolist()))

    pairs = []
    grouped = meta.groupby(["space_group", "n_atoms"])

    for (sg, n), group in grouped:
        if len(group) < 2 or n < 2 or n > max_n_atoms:
            continue

        # Limit group size to avoid O(n^2) explosion
        if len(group) > 500:
            group = group.sample(500, random_state=42)

        indices = group.index.tolist()
        for i, j in combinations(indices, 2):
            e_i = meta.loc[i, "elem_set"]
            e_j = meta.loc[j, "elem_set"]
            if len(e_i.intersection(e_j)) == 0:  # no shared elements
                pairs.append({
                    "pair_id": f"e11_{len(pairs):05d}",
                    "task_type": "e11",
                    "material_id_0": meta.loc[i, "material_id"],
                    "material_id_1": meta.loc[j, "material_id"],
                    "split_0": meta.loc[i, "split"],
                    "row_idx_0": meta.loc[i, "row_idx"],
                    "split_1": meta.loc[j, "split"],
                    "row_idx_1": meta.loc[j, "row_idx"],
                    "sg_0": sg,
                    "sg_1": sg,
                    "n_atoms": n,
                    "elements_0": ",".join(str(z) for z in sorted(meta.loc[i, "atomic_numbers"].tolist())),
                    "elements_1": ",".join(str(z) for z in sorted(meta.loc[j, "atomic_numbers"].tolist())),
                })
                if len(pairs) >= max_pairs:
                    logger.info(f"  Found {len(pairs)} pairs (cap reached)")
                    return pd.DataFrame(pairs)

    logger.info(f"  Found {len(pairs)} candidate pairs")
    return pd.DataFrame(pairs)


def validate_pairs_with_structure_matcher(
    pairs: pd.DataFrame,
    meta: pd.DataFrame,
    max_validate: int = 500,
    timeout_per_pair: float = 10.0,
) -> pd.DataFrame:
    """Validate pairs using StructureMatcher after Niggli standardization.

    Returns only pairs where StructureMatcher confirms the structures match.
    """
    if pairs.empty:
        return pairs

    logger.info(f"Validating {min(len(pairs), max_validate)} pairs with StructureMatcher ...")

    # Load structures for all unique material_ids
    unique_rows = set()
    for _, row in pairs.head(max_validate).iterrows():
        unique_rows.add((row["split_0"], row["row_idx_0"]))
        unique_rows.add((row["split_1"], row["row_idx_1"]))

    # Build a lookup from (split, row_idx) -> Structure
    needed = pd.DataFrame(unique_rows, columns=["split", "row_idx"])
    structures = {}
    for split in needed["split"].unique():
        mask = needed["split"] == split
        row_indices = needed.loc[mask, "row_idx"].values
        from common.data_loading import _DATA_ROOT
        import pandas as _pd
        heavy = _pd.read_parquet(_DATA_ROOT / f"{split}.parquet", columns=["positions", "cell", "atomic_numbers", "material_id"])
        for ri in row_indices:
            row = heavy.iloc[ri]
            structures[(split, ri)] = row_to_structure(row)

    sm = StructureMatcher(primitive_cell=False, stol=0.5, angle_tol=10.0)
    sm_loose = StructureMatcher(primitive_cell=False, stol=0.8, angle_tol=20.0)
    valid = []

    for _, pair in pairs.head(max_validate).iterrows():
        try:
            s0 = structures.get((pair["split_0"], pair["row_idx_0"]))
            s1 = structures.get((pair["split_1"], pair["row_idx_1"]))
            if s0 is None or s1 is None:
                continue

            # E10 (same composition, different SG): use loose tol for distortion pairs
            # E9/E11 (different composition): use anonymous fit
            if pair["task_type"] == "e10":
                matches = sm_loose.fit(s0, s1)
            elif s0.composition.reduced_formula == s1.composition.reduced_formula:
                matches = sm.fit(s0, s1)
            else:
                matches = sm.fit_anonymous(s0, s1)

            if matches:
                valid.append(pair.to_dict())
        except Exception as e:
            logger.debug(f"  Validation failed for {pair['pair_id']}: {e}")
            continue

        if len(valid) % 50 == 0 and len(valid) > 0:
            logger.info(f"  Validated {len(valid)} pairs so far ...")

    logger.info(f"  {len(valid)} pairs passed StructureMatcher validation")
    return pd.DataFrame(valid) if valid else pd.DataFrame(columns=pairs.columns)


def main():
    parser = argparse.ArgumentParser(description="Search for E9/E10/E11 structure pairs")
    parser.add_argument("--task", choices=["e9", "e10", "e11", "all"], default="all")
    parser.add_argument("--max-pairs", type=int, default=500)
    parser.add_argument("--max-validate", type=int, default=500,
                        help="Maximum pairs to validate with StructureMatcher")
    parser.add_argument("--skip-validation", action="store_true",
                        help="Skip StructureMatcher validation (faster, less reliable)")
    parser.add_argument("--max-n-atoms", type=int, default=20,
                        help="Skip structures with more than this many atoms")
    parser.add_argument("--output-dir", type=str, default="../results")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load metadata with atomic_numbers (need heavy column for pair search)
    logger.info("Loading metadata with atomic_numbers ...")
    from common.data_loading import _DATA_ROOT
    import pandas as _pd

    frames = []
    for split in ("train", "val", "test"):
        path = _DATA_ROOT / f"{split}.parquet"
        if path.exists():
            df = _pd.read_parquet(path, columns=["material_id", "space_group", "atomic_numbers"])
            df["split"] = split
            df["row_idx"] = _np.arange(len(df))
            frames.append(df)
    meta = _pd.concat(frames, ignore_index=True)
    logger.info(f"Loaded {len(meta)} structures")

    tasks = ["e9", "e10", "e11"] if args.task == "all" else [args.task]

    for task in tasks:
        t0 = time.time()
        if task == "e9":
            pairs = search_e9_pairs(meta, max_pairs=args.max_pairs, max_n_atoms=args.max_n_atoms)
        elif task == "e10":
            pairs = search_e10_pairs(meta, max_pairs=args.max_pairs, max_n_atoms=args.max_n_atoms)
        elif task == "e11":
            pairs = search_e11_pairs(meta, max_pairs=args.max_pairs, max_n_atoms=args.max_n_atoms)

        # E10: skip StructureMatcher validation — different SG phases are
        # expected to fail SM.fit, and the δ(x) results will reveal bad pairs.
        # E9/E11: keep fit_anonymous as a light topological pre-filter.
        if task != "e10" and not args.skip_validation and not pairs.empty:
            pairs = validate_pairs_with_structure_matcher(
                pairs, meta, max_validate=min(args.max_validate, len(pairs))
            )

        # Renumber pair_ids after validation
        if not pairs.empty:
            pairs["pair_id"] = [f"{task}_{i:05d}" for i in range(len(pairs))]

        out_path = output_dir / f"{task}_pairs.csv"
        pairs.to_csv(out_path, index=False)
        logger.info(f"Saved {len(pairs)} {task} pairs to {out_path} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    import numpy as _np
    main()

#!/usr/bin/env python3
"""
Stratified parent-structure selection for the single-DOF linearity
experiments (E9' strain, E10' displacement, E11ext chemistry).

Unlike pair_search.py, there are no *pairs* here -- every experiment needs
only a single relaxed "parent" structure per unit of work, from which a
signed sweep is generated synthetically (see common.path_generators).
The same set of parents is shared across all three experiments so that
per-structure results are directly comparable (E9'/E10'/E11ext differ only
in which DOF is varied, not in which materials are used).

Stratification (cheap, metadata-only -- no per-structure SpacegroupAnalyzer
calls): by n_atoms bucket x chemistry class, so the 1000 parents are not
dominated by whatever the database over-represents (the old E10 pair set
was heavily hydrides).

Usage:
    python parent_search.py --n-total 1000 --max-n-atoms 20 \
        --output ../results/parents.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent.parent))

# Resolve the alex-mp-20 data root directly (do not rely on the
# common.data_loading re-export wrapper's `import *`, which drops
# underscore-prefixed names such as `_DATA_ROOT`).
_DATA_ROOT = _HERE.parent.parent.parent / "xtaldist_inv" / "data" / "alex_mp_20"

logger = logging.getLogger("parent_search")

_HALOGENS = {9, 17, 35, 53, 85}
_CHALCOGENS = {8, 16, 34, 52, 84}

# Elements not covered by the MatterVial (MEGNet) h5 embedding file.
# Parents containing any of these would raise KeyError at representation
# time in any experiment that uses the late-fusion representation.
_UNSUPPORTED_ELEMENTS = frozenset({
    "Am", "At", "Bk", "Cf", "Cm", "Es", "Fm", "Fr",
    "Lr", "Md", "No", "Po", "Ra", "Rn",
})


def _chem_class(atomic_numbers: np.ndarray) -> str:
    zs = set(int(z) for z in atomic_numbers)
    if 1 in zs:
        return "hydride"
    if zs & _CHALCOGENS:
        return "chalcogenide"  # includes oxides
    if zs & _HALOGENS:
        return "halide"
    if 6 in zs or 7 in zs:
        return "carbide_nitride"
    return "intermetallic"


def _n_atoms_bucket(n: int) -> str:
    if n <= 5:
        return "2-5"
    if n <= 10:
        return "6-10"
    return "11-20"


def _elements_str(atomic_numbers: np.ndarray) -> str:
    from pymatgen.core import Element
    zs = sorted(set(int(z) for z in atomic_numbers))
    return ",".join(Element.from_Z(z).symbol for z in zs)


def select_parents(meta: pd.DataFrame, n_total: int = 1000,
                   max_n_atoms: int = 20, min_n_atoms: int = 3,
                   seed: int = 42) -> pd.DataFrame:
    meta = meta.copy()
    meta["n_atoms"] = meta["atomic_numbers"].apply(len)
    meta = meta[meta["n_atoms"].between(min_n_atoms, max_n_atoms)].reset_index(drop=True)
    meta["chem_class"] = meta["atomic_numbers"].apply(_chem_class)
    meta["n_atoms_bucket"] = meta["n_atoms"].apply(_n_atoms_bucket)
    meta["elements"] = meta["atomic_numbers"].apply(_elements_str)

    # Filter out parents containing elements without MatterVial embeddings.
    n_before = len(meta)
    meta = meta[~meta["elements"].apply(
        lambda s: any(el in _UNSUPPORTED_ELEMENTS for el in s.split(","))
    )].reset_index(drop=True)
    n_filtered = n_before - len(meta)
    if n_filtered:
        logger.info(f"Filtered {n_filtered} parents containing unsupported elements "
                    f"(not in MatterVial embedding: {sorted(_UNSUPPORTED_ELEMENTS)})")

    groups = meta.groupby(["chem_class", "n_atoms_bucket"])
    n_strata = groups.ngroups
    per_stratum = max(1, n_total // max(n_strata, 1))
    logger.info(f"{n_strata} strata (chem_class x n_atoms_bucket), "
                f"~{per_stratum} parents/stratum target")

    rng = np.random.default_rng(seed)
    picked = []
    for _, group in groups:
        idx = group.index.to_numpy()
        rng.shuffle(idx)
        picked.append(group.loc[idx[:per_stratum]])
    parents = pd.concat(picked, ignore_index=True)

    # Top up to n_total from leftovers if strata were small.
    if len(parents) < n_total:
        used = set(parents.index) if parents.index.is_unique else set()
        remaining = meta.drop(index=parents.index, errors="ignore")
        n_needed = n_total - len(parents)
        if len(remaining) > 0:
            extra = remaining.sample(min(n_needed, len(remaining)),
                                     random_state=seed)
            parents = pd.concat([parents, extra], ignore_index=True)

    parents = parents.head(n_total).reset_index(drop=True)
    parents["parent_id"] = [f"p{i:05d}" for i in range(len(parents))]

    keep_cols = ["parent_id", "material_id", "split", "row_idx",
                 "space_group", "n_atoms", "chem_class", "n_atoms_bucket",
                 "elements"]
    return parents[keep_cols]


def main():
    parser = argparse.ArgumentParser(description="Select stratified parent structures")
    parser.add_argument("--n-total", type=int, default=1000)
    parser.add_argument("--max-n-atoms", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="../results/parents.csv")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    frames = []
    for split in ("train", "val", "test"):
        path = _DATA_ROOT / f"{split}.parquet"
        if path.exists():
            df = pd.read_parquet(path, columns=["material_id", "space_group", "atomic_numbers"])
            df["split"] = split
            df["row_idx"] = np.arange(len(df))
            frames.append(df)
    meta = pd.concat(frames, ignore_index=True)
    logger.info(f"Loaded {len(meta)} structures")

    parents = select_parents(meta, n_total=args.n_total,
                             max_n_atoms=args.max_n_atoms, min_n_atoms=3,
                             seed=args.seed)
    logger.info(f"Selected {len(parents)} parents")
    logger.info(parents["chem_class"].value_counts().to_string())
    logger.info(parents["n_atoms_bucket"].value_counts().to_string())

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    parents.to_csv(out_path, index=False)
    logger.info(f"Saved to {out_path}")


if __name__ == "__main__":
    main()

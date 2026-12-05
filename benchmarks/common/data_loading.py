"""
Data loading utilities for E5 completeness experiments.

Pools alex_mp_20 parquet splits, builds pymatgen Structures, and provides
crystal-system stratified sampling via space-group symbol lookup.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from pymatgen.core import Structure, Lattice
from pymatgen.symmetry.groups import SpaceGroup

logger = logging.getLogger(__name__)

# Default data root (alex_mp_20 parquet files). The xtaldist_inv run directory
# is a sibling of the repository by default; override it with $XTALDIST_INV.
_XTALDIST_INV = Path(os.environ.get(
    "XTALDIST_INV", Path(__file__).resolve().parents[3] / "xtaldist_inv"))
_DATA_ROOT = _XTALDIST_INV / "data" / "alex_mp_20"

# 89-element vocabulary ordered by atomic number (matches xtaldist_inv convention)
ELEMENT_LIST = [
    'H', 'He', 'Li', 'Be', 'B', 'C', 'N', 'O', 'F', 'Ne',
    'Na', 'Mg', 'Al', 'Si', 'P', 'S', 'Cl', 'Ar',
    'K', 'Ca', 'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn',
    'Ga', 'Ge', 'As', 'Se', 'Br', 'Kr',
    'Rb', 'Sr', 'Y', 'Zr', 'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd',
    'In', 'Sn', 'Sb', 'Te', 'I', 'Xe',
    'Cs', 'Ba', 'La', 'Ce', 'Pr', 'Nd', 'Pm', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy',
    'Ho', 'Er', 'Tm', 'Yb', 'Lu', 'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt',
    'Au', 'Hg', 'Tl', 'Pb', 'Bi', 'Po', 'At', 'Rn',
]
ELEMENT_TO_IDX = {elem: idx for idx, elem in enumerate(ELEMENT_LIST)}


_SPG_CACHE: dict[str, int] = {}


def spg_symbol_to_int(symbol: str) -> int:
    """Convert a space-group Hermann-Mauguin symbol to its int number (cached)."""
    if symbol not in _SPG_CACHE:
        _SPG_CACHE[symbol] = SpaceGroup(symbol).int_number
    return _SPG_CACHE[symbol]


def spg_to_crystal_system(spg_number: int) -> str:
    """Map space group number (1-230) to crystal system name."""
    if 1 <= spg_number <= 2:
        return "triclinic"
    elif 3 <= spg_number <= 15:
        return "monoclinic"
    elif 16 <= spg_number <= 74:
        return "orthorhombic"
    elif 75 <= spg_number <= 142:
        return "tetragonal"
    elif 143 <= spg_number <= 167:
        return "trigonal"
    elif 168 <= spg_number <= 194:
        return "hexagonal"
    elif 195 <= spg_number <= 230:
        return "cubic"
    else:
        return "unknown"


# Lightweight columns for metadata-only loading (no coordinate arrays)
_METADATA_COLS = ["material_id", "space_group", "chemical_system"]


def load_metadata(
    data_root: Optional[Path] = None,
    splits: tuple[str, ...] = ("train", "val", "test"),
) -> pd.DataFrame:
    """Load only lightweight metadata columns from all splits.

    Returns a DataFrame with material_id, space_group, chemical_system,
    split, and derived sg_number / crystal_system columns.
    Uses ~85 MB for the full alex-mp-20 dataset.
    """
    if data_root is None:
        data_root = _DATA_ROOT
    data_root = Path(data_root)

    frames = []
    for split in splits:
        path = data_root / f"{split}.parquet"
        if not path.exists():
            logger.warning(f"Parquet split not found: {path}")
            continue
        logger.info(f"Loading metadata from {split}.parquet ...")
        df = pd.read_parquet(path, columns=_METADATA_COLS)
        df["split"] = split
        df["row_idx"] = np.arange(len(df))
        frames.append(df)

    pooled = pd.concat(frames, ignore_index=True)
    logger.info(f"Pooled {len(pooled)} structures from {len(frames)} splits")
    return add_crystal_system(pooled)


def load_selected_structures(
    selected: pd.DataFrame,
    data_root: Optional[Path] = None,
) -> pd.DataFrame:
    """Load heavy coordinate columns (positions, cell, atomic_numbers) for selected rows.

    Parameters
    ----------
    selected : DataFrame
        Must contain 'split' and 'row_idx' columns (from load_metadata + sampling).
    data_root : Path, optional
        Directory with parquet files. Defaults to xtaldist_inv/data/alex_mp_20.

    Returns
    -------
    DataFrame with positions, cell, atomic_numbers merged into the selected rows.
    """
    if data_root is None:
        data_root = _DATA_ROOT
    data_root = Path(data_root)

    heavy_cols = ["positions", "cell", "atomic_numbers"]
    merged_parts = []

    for split in selected["split"].unique():
        mask = selected["split"] == split
        row_indices = selected.loc[mask, "row_idx"].values
        path = data_root / f"{split}.parquet"
        logger.info(f"Loading {len(row_indices)} heavy rows from {split}.parquet ...")

        # Read only heavy columns for the full split, then filter by row index
        heavy = pd.read_parquet(path, columns=heavy_cols)
        heavy = heavy.iloc[row_indices].reset_index(drop=True)

        part = selected.loc[mask].reset_index(drop=True).copy()
        for col in heavy_cols:
            part[col] = heavy[col].values
        merged_parts.append(part)

    return pd.concat(merged_parts, ignore_index=True)


def load_composition_sample(
    n_samples: int = 100_000,
    data_root: Optional[Path] = None,
    splits: tuple[str, ...] = ("train", "val", "test"),
    seed: int = 42,
) -> tuple[np.ndarray, list[str]]:
    """Load atomic_numbers for a random sample of structures.

    Avoids loading positions/cell. Returns count vectors and material_ids.

    Returns
    -------
    count_vectors : (n_samples, 89) array of composition counts
    material_ids : list of material_id strings
    """
    if data_root is None:
        data_root = _DATA_ROOT
    data_root = Path(data_root)

    # First pass: load metadata to get total count and sample indices
    meta = load_metadata(data_root, splits)
    total = len(meta)
    n = min(n_samples, total)
    rng = np.random.default_rng(seed)
    sample_idx = rng.choice(total, size=n, replace=False)
    sampled = meta.iloc[sample_idx].reset_index(drop=True)

    # Second pass: load only atomic_numbers for selected rows
    count_vectors = np.zeros((n, len(ELEMENT_LIST)), dtype=np.float64)
    material_ids = [""] * n

    for split in sampled["split"].unique():
        mask = sampled["split"] == split
        positions_in_sample = np.where(mask.values)[0]  # row indices in `sampled`
        row_indices = sampled.loc[mask, "row_idx"].values
        path = data_root / f"{split}.parquet"
        logger.info(f"Loading atomic_numbers for {mask.sum()} rows from {split}.parquet ...")
        an_df = pd.read_parquet(path, columns=["atomic_numbers", "material_id"])
        for i, ridx in enumerate(row_indices):
            row = an_df.iloc[ridx]
            pos = positions_in_sample[i]
            count_vectors[pos] = extract_composition_histogram(
                np.array(row["atomic_numbers"], dtype=int)
            )
            material_ids[pos] = row["material_id"]

    return count_vectors, material_ids


def add_crystal_system(df: pd.DataFrame) -> pd.DataFrame:
    """Add 'sg_number' and 'crystal_system' columns from 'space_group' symbols.

    Uses a dict cache so each unique symbol is resolved only once.
    """
    unique_syms = df["space_group"].unique()
    sym_map: dict[str, int] = {}
    failures = 0
    for sym in unique_syms:
        try:
            sym_map[sym] = spg_symbol_to_int(sym)
        except Exception:
            sym_map[sym] = -1
            failures += 1
    if failures:
        logger.warning(f"Space-group symbol lookup failed for {failures} unique symbols")
    df = df.copy()
    df["sg_number"] = df["space_group"].map(sym_map).astype(int)
    df["crystal_system"] = df["sg_number"].map(spg_to_crystal_system)
    return df


def stratified_sample_by_crystal_system(
    df: pd.DataFrame,
    n_per_system: int = 100,
    seed: int = 42,
) -> pd.DataFrame:
    """Sample n_per_system structures per crystal system (7 systems).

    Falls back to all available if fewer than n_per_system.
    """
    rng = np.random.default_rng(seed)
    parts = []
    for system in ["triclinic", "monoclinic", "orthorhombic", "tetragonal",
                   "trigonal", "hexagonal", "cubic"]:
        subset = df[df["crystal_system"] == system]
        if len(subset) == 0:
            logger.warning(f"No structures for crystal system: {system}")
            continue
        if len(subset) <= n_per_system:
            parts.append(subset)
            logger.info(f"  {system}: {len(subset)} (all available)")
        else:
            sampled = subset.sample(n=n_per_system, random_state=int(rng.integers(0, 2**31)))
            parts.append(sampled)
            logger.info(f"  {system}: {n_per_system} sampled from {len(subset)}")
    result = pd.concat(parts, ignore_index=True)
    logger.info(f"Stratified sample: {len(result)} structures across {len(parts)} crystal systems")
    return result


def row_to_structure(row: pd.Series) -> Structure:
    """Build a pymatgen Structure from a parquet row."""
    cell = np.array([list(v) for v in row["cell"]], dtype=float)
    positions = np.array([list(v) for v in row["positions"]], dtype=float)
    atomic_numbers = np.array(row["atomic_numbers"], dtype=int)
    return Structure(
        lattice=Lattice(cell),
        species=atomic_numbers,
        coords=positions,
        coords_are_cartesian=True,
    )


# Precompute Z→element-index lookup (atomic number 1..118 → index in ELEMENT_LIST)
from pymatgen.core import Element as _Element
_Z_TO_EIDX = np.full(119, -1, dtype=np.int32)
for _i, _sym in enumerate(ELEMENT_LIST):
    _Z_TO_EIDX[_Element(_sym).Z] = _i


def extract_composition_histogram(atomic_numbers: np.ndarray) -> np.ndarray:
    """Compute 89-D composition count vector from atomic numbers (vectorized)."""
    h = np.zeros(len(ELEMENT_LIST), dtype=np.float64)
    zs = np.asarray(atomic_numbers, dtype=int)
    valid = (zs >= 1) & (zs < 119)
    idxs = _Z_TO_EIDX[zs[valid]]
    ok = idxs >= 0
    np.add.at(h, idxs[ok], 1.0)
    return h

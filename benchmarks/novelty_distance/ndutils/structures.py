"""Structure loaders for the novelty-distance benchmarks.

Sources
-------
alex_mp_20 : parquets with Cartesian ``positions``, ``cell`` (3x3) and
             ``atomic_numbers`` columns plus labels (space_group,
             energy_above_hull, dft_band_gap, chemical_system).
mp20       : DiffCSP-format CSVs (train/val/test) with a ``cif`` column.
xtalmet    : pickled lists of pymatgen Structures (10k per generator).
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Lattice, Structure

from .paths import ALEX_MP20_DIR, MP20_DIR, XTALMET_DIR

LABEL_COLS = [
    "material_id",
    "space_group",
    "chemical_system",
    "energy_above_hull",
    "dft_band_gap",
    "dft_bulk_modulus",
]


def _row_to_structure(row: dict) -> Structure:
    return Structure(
        lattice=Lattice(np.stack([np.asarray(r, float) for r in row["cell"]])),
        species=[int(z) for z in row["atomic_numbers"]],
        coords=np.stack([np.asarray(r, float) for r in row["positions"]]),
        coords_are_cartesian=True,
    )


def load_alex_mp20(
    split: str = "val",
    n: int | None = None,
    seed: int = 42,
    columns: list[str] | None = None,
    data_dir: Path = ALEX_MP20_DIR,
) -> tuple[list[Structure], pd.DataFrame]:
    """Load structures + labels from the Alex-MP-20 parquets.

    Returns (structures, labels_df) where labels_df keeps the columns
    present in LABEL_COLS (subset available in the file).
    """
    path = Path(data_dir) / f"{split}.parquet"
    df = pd.read_parquet(path)
    if n is not None and n < len(df):
        df = df.sample(n=n, random_state=seed).reset_index(drop=True)
    structures = [_row_to_structure(r) for r in df.to_dict("records")]
    labels = df[[c for c in LABEL_COLS if c in df.columns]].copy()
    return structures, labels


def load_mp20(
    split: str = "val",
    n: int | None = None,
    seed: int = 42,
    data_dir: Path = MP20_DIR,
) -> tuple[list[Structure], pd.DataFrame]:
    """Load the original MP-20 (CDVAE/DiffCSP split) CSVs."""
    path = Path(data_dir) / f"{split}.csv"
    df = pd.read_csv(path, index_col=0)
    if n is not None and n < len(df):
        df = df.sample(n=n, random_state=seed).reset_index(drop=True)
    structures = [Structure.from_str(c, fmt="cif") for c in df["cif"]]
    keep = [c for c in ("material_id", "pretty_formula", "e_above_hull",
                        "formation_energy_per_atom", "band_gap",
                        "spacegroup.number") if c in df.columns]
    return structures, df[keep].copy()


def load_xtalmet(name: str, data_dir: Path = XTALMET_DIR) -> list[Structure]:
    """Load generated samples of a published generator (10k structures).

    ``name`` is one of mattergen, diffcsp, diffcsppp, cdvae, adit,
    chemeleon (files downloaded by the TNovD repo's script).
    """
    path = Path(data_dir) / f"{name}.pkl"
    with open(path, "rb") as fh:
        return pickle.load(fh)

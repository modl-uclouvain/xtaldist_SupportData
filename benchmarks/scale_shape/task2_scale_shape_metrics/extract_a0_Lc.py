#!/usr/bin/env python3
"""Extract a0 and Lc characteristic lengths for the MP-20 top-15 cohort.

a0 = AMD[0] (first shell, nearest-neighbour distance).
Lc = (V / n)^(1/3) from pymatgen Structure volume and atom count.

Usage:
    python extract_a0_Lc.py [--cohort-dir DIR] [--output CSV]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Structure

_HERE = Path(__file__).resolve().parent
_DEFAULT_COHORT = _HERE.parent / "task1_mp20_cohort"
_DEFAULT_OUTPUT = _HERE.parent / "task2_scale_shape_metrics" / "results" / "mp20_E3_scalars.csv"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort-dir", type=Path, default=_DEFAULT_COHORT,
                   help="Directory with mp20_{metadata,amd_embeddings,full}_top15_sg.csv")
    p.add_argument("--output", type=Path, default=_DEFAULT_OUTPUT)
    args = p.parse_args()

    meta_csv = args.cohort_dir / "mp20_metadata_top15_sg.csv"
    amd_csv = args.cohort_dir / "mp20_amd_embeddings_top15_sg.csv"
    full_csv = args.cohort_dir / "mp20_full_top15_sg.csv"

    meta = pd.read_csv(meta_csv)
    amd = pd.read_csv(amd_csv)
    full = pd.read_csv(full_csv)

    print(f"Metadata rows: {len(meta)}")
    print(f"AMD rows:      {len(amd)}")
    print(f"Full rows:     {len(full)}")

    for name, df in {"metadata": meta, "AMD": amd, "full dataset": full}.items():
        if "material_id" not in df.columns:
            raise ValueError(f"{name} is missing material_id")

    if "cif" not in full.columns:
        raise ValueError("The full top-15 CSV does not contain a cif column.")

    for df in [meta, amd, full]:
        df["material_id"] = df["material_id"].astype(str)

    if not (len(meta) == len(amd) == len(full)):
        raise ValueError("Metadata, AMD, and full structure files do not have the same number of rows.")

    if not np.array_equal(meta["material_id"].to_numpy(), amd["material_id"].to_numpy()):
        raise ValueError("material_id ordering differs between metadata and AMD.")
    if not np.array_equal(meta["material_id"].to_numpy(), full["material_id"].to_numpy()):
        raise ValueError("material_id ordering differs between metadata and full structures.")

    excluded_columns = {
        "row_id", "material_id", "spacegroup_number",
        "pretty_formula", "spacegroup_symbol", "crystal_system",
    }
    amd_columns = [
        col for col in amd.columns
        if col not in excluded_columns and pd.api.types.is_numeric_dtype(amd[col])
    ]
    if not amd_columns:
        raise ValueError("No numeric AMD feature columns were detected.")

    def amd_sort_key(column):
        if column.startswith("amd_"):
            suffix = column.replace("amd_", "")
            if suffix.isdigit():
                return (0, int(suffix))
        return (1, column)

    amd_columns = sorted(amd_columns, key=amd_sort_key)
    print(f"Detected AMD dimension: {len(amd_columns)}")

    a0 = pd.to_numeric(amd[amd_columns[0]], errors="coerce").to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(a0)):
        raise ValueError("a0 contains NaN or infinite values.")
    if np.any(a0 <= 0):
        raise ValueError("Non-positive a0 values found.")

    lc_values = []
    volumes = []
    atom_counts = []
    failed_rows = []

    for idx, row in full.iterrows():
        material_id = row["material_id"]
        cif_text = row["cif"]
        try:
            if pd.isna(cif_text) or not str(cif_text).strip():
                raise ValueError("empty CIF")
            structure = Structure.from_str(str(cif_text), fmt="cif")
            volume = float(structure.volume)
            n_atoms = int(len(structure))
            if not np.isfinite(volume) or volume <= 0:
                raise ValueError(f"invalid volume: {volume}")
            if n_atoms <= 0:
                raise ValueError(f"invalid atom count: {n_atoms}")
            lc = (volume / n_atoms) ** (1.0 / 3.0)
            volumes.append(volume)
            atom_counts.append(n_atoms)
            lc_values.append(lc)
        except Exception as exc:
            failed_rows.append({"row_index": idx, "material_id": material_id, "error": repr(exc)})
            volumes.append(np.nan)
            atom_counts.append(np.nan)
            lc_values.append(np.nan)

    if failed_rows:
        failed_path = args.output.parent / "mp20_E3_Lc_parse_failures.csv"
        pd.DataFrame(failed_rows).to_csv(failed_path, index=False)
        raise RuntimeError(f"Failed to parse {len(failed_rows)} CIF structures. Details: {failed_path}")

    scalars = meta[
        [c for c in [
            "row_id", "original_global_index", "split", "material_id",
            "pretty_formula", "spacegroup_number", "spacegroup_symbol", "crystal_system",
        ] if c in meta.columns]
    ].copy()
    scalars["a0"] = a0
    scalars["volume_A3"] = np.asarray(volumes, dtype=np.float64)
    scalars["n_atoms"] = np.asarray(atom_counts, dtype=np.int64)
    scalars["Lc_A"] = np.asarray(lc_values, dtype=np.float64)
    scalars["Lc"] = scalars["Lc_A"]

    for col in ["a0", "volume_A3", "n_atoms", "Lc_A"]:
        if not np.isfinite(scalars[col].to_numpy(dtype=float)).all():
            raise ValueError(f"Invalid values found in column: {col}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    scalars.to_csv(args.output, index=False)
    print(f"\nSaved: {args.output}")
    print(f"Structures: {len(scalars)}")
    print(f"a0 range:   {scalars['a0'].min():.6f} - {scalars['a0'].max():.6f} Å")
    print(f"Lc range:   {scalars['Lc_A'].min():.6f} - {scalars['Lc_A'].max():.6f} Å")


if __name__ == "__main__":
    main()

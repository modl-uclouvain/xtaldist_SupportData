#!/usr/bin/env python3
"""Compute mean nMAE across 29 properties and generate the LaTeX table row.

Usage:
    python compute_summary.py [--input CSV] [--output-dir DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
_DEFAULT_INPUT = _HERE / "results" / "e6_ElMD_nmae_per_property.csv"
_DEFAULT_OUTPUT = _HERE / "results"

EXPECTED_PROPERTIES = 29
N_DECIMALS = 3


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=_DEFAULT_INPUT)
    p.add_argument("--output-dir", type=Path, default=_DEFAULT_OUTPUT)
    args = p.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input file not found: {args.input}")

    df = pd.read_csv(args.input, low_memory=False)

    if "nmae" not in df.columns:
        raise ValueError(f"Input CSV must contain 'nmae' column. Found: {list(df.columns)}")
    if "property" not in df.columns:
        raise ValueError("Input CSV must contain 'property' column")

    df["nmae"] = pd.to_numeric(df["nmae"], errors="coerce")
    valid = df.loc[np.isfinite(df["nmae"].to_numpy(dtype=float))].copy()

    if valid.empty:
        raise ValueError("No finite nMAE values found")
    if valid["property"].duplicated().any():
        raise ValueError(f"Duplicate properties: {valid.loc[valid['property'].duplicated(keep=False), 'property'].drop_duplicates().tolist()}")
    if len(valid) != EXPECTED_PROPERTIES:
        raise ValueError(f"Expected {EXPECTED_PROPERTIES} properties, found {len(valid)}")

    mean_nmae = float(valid["nmae"].mean())

    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary = pd.DataFrame([{"method": "ElMD", "n_properties": len(valid), "mean_nmae": mean_nmae}])
    summary.to_csv(args.output_dir / "e6_ElMD_mean_nmae.csv", index=False)

    latex_row = f"ElMD ($k=10$, mod-petti) & {mean_nmae:.{N_DECIMALS}f} \\\\"
    (args.output_dir / "e6_ElMD_table_row.txt").write_text(latex_row + "\n", encoding="utf-8")

    print(f"Properties: {len(valid)}")
    print(f"Mean nMAE:  {mean_nmae:.10f}")
    print(f"Table row:  {latex_row}")
    print(f"Saved to:   {args.output_dir}")


if __name__ == "__main__":
    main()

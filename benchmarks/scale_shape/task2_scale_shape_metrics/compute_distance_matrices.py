#!/usr/bin/env python3
"""Compute a0- and Lc-normalised AMD distance matrices (L-infinity norm).

Usage:
    python compute_distance_matrices.py [--cohort-dir DIR] [--scalars CSV] [--output-dir DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform

_HERE = Path(__file__).resolve().parent
_DEFAULT_COHORT = _HERE.parent / "task1_mp20_cohort"
_DEFAULT_SCALARS = _HERE / "results" / "mp20_E3_scalars.csv"
_DEFAULT_OUTPUT = _HERE / "results"

DISTANCE_METRIC = "chebyshev"
DIST_DTYPE = np.float32


def detect_amd_columns(df: pd.DataFrame):
    excluded = {
        "row_id", "original_global_index", "split", "row_in_split",
        "material_id", "pretty_formula", "formula_from_amd",
        "spacegroup_number", "spacegroup_symbol", "crystal_system",
    }
    amd_cols = [c for c in df.columns
               if c not in excluded and pd.api.types.is_numeric_dtype(df[c])]

    def sort_key(col):
        if col.startswith("amd_"):
            suffix = col.replace("amd_", "")
            if suffix.isdigit():
                return (0, int(suffix))
        return (1, col)

    amd_cols = sorted(amd_cols, key=sort_key)
    if not amd_cols:
        raise ValueError("No numeric AMD feature columns detected.")
    return amd_cols


def check_alignment(amd_df, scalars_df):
    if len(amd_df) != len(scalars_df):
        raise ValueError(f"Row mismatch: AMD={len(amd_df)}, scalars={len(scalars_df)}")
    if not np.array_equal(
        amd_df["material_id"].astype(str).to_numpy(),
        scalars_df["material_id"].astype(str).to_numpy(),
    ):
        raise ValueError("material_id ordering mismatch")


def build_output_embedding_df(base_df, X_norm, amd_cols):
    keep_cols = [c for c in [
        "row_id", "original_global_index", "split", "row_in_split",
        "material_id", "pretty_formula", "spacegroup_number",
        "spacegroup_symbol", "crystal_system",
    ] if c in base_df.columns]
    out = base_df[keep_cols].copy()
    feat_df = pd.DataFrame(X_norm, columns=amd_cols, index=base_df.index)
    return pd.concat([out, feat_df], axis=1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort-dir", type=Path, default=_DEFAULT_COHORT)
    p.add_argument("--scalars", type=Path, default=_DEFAULT_SCALARS)
    p.add_argument("--output-dir", type=Path, default=_DEFAULT_OUTPUT)
    args = p.parse_args()

    amd_csv = args.cohort_dir / "mp20_amd_embeddings_top15_sg.csv"
    amd_df = pd.read_csv(amd_csv)
    scalars_df = pd.read_csv(args.scalars)
    check_alignment(amd_df, scalars_df)

    amd_cols = detect_amd_columns(amd_df)
    print(f"[INFO] {len(amd_cols)} AMD columns, first: {amd_cols[0]}")

    X_raw = amd_df[amd_cols].to_numpy(dtype=np.float64)
    a0 = pd.to_numeric(scalars_df["a0"], errors="raise").to_numpy(dtype=np.float64)
    Lc = pd.to_numeric(
        scalars_df.get("Lc", scalars_df.get("Lc_A")),
        errors="raise",
    ).to_numpy(dtype=np.float64)

    X_a0 = X_raw / a0[:, None]
    X_Lc = X_raw / Lc[:, None]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    a0_df = build_output_embedding_df(amd_df, X_a0, amd_cols)
    lc_df = build_output_embedding_df(amd_df, X_Lc, amd_cols)
    a0_df.to_csv(args.output_dir / "mp20_E3_amd_a0_normalized.csv", index=False)
    lc_df.to_csv(args.output_dir / "mp20_E3_amd_Lc_normalized.csv", index=False)

    order_cols = [c for c in [
        "row_id", "original_global_index", "split", "row_in_split",
        "material_id", "pretty_formula", "spacegroup_number",
        "spacegroup_symbol", "crystal_system",
    ] if c in amd_df.columns]
    amd_df[order_cols].to_csv(args.output_dir / "mp20_E3_distance_order.csv", index=False)

    print(f"[INFO] Computing D_a0 (metric={DISTANCE_METRIC})")
    D_a0 = squareform(pdist(X_a0, metric=DISTANCE_METRIC)).astype(DIST_DTYPE)
    print(f"[INFO] Computing D_Lc (metric={DISTANCE_METRIC})")
    D_Lc = squareform(pdist(X_Lc, metric=DISTANCE_METRIC)).astype(DIST_DTYPE)

    np.save(args.output_dir / "mp20_E3_D_a0.npy", D_a0)
    np.save(args.output_dir / "mp20_E3_D_Lc.npy", D_Lc)
    print(f"[DONE] D_a0: {D_a0.shape}, D_Lc: {D_Lc.shape}")


if __name__ == "__main__":
    main()

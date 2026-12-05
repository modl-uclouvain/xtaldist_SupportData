#!/usr/bin/env python3
"""
Analysis for the redesigned single-DOF experiments (E9' strain,
E10' displacement, E11ext chemistry).

For every results CSV:
  - per (path_id, block): least-squares shape fit delta(x) ~ a*x(1-x)
    (reused from analysis/shape_analysis.py's convention)
  - per (amplitude tier, block): median/IQR of delta(x=0.5) across paths
    -- the amplitude-vs-curvature curve that is the headline deliverable
    of the redesign (see E_linearity_overview.md)
  - "linear regime radius": smallest amplitude tier at which the median
    delta(0.5) for a given block first exceeds --threshold (default 0.05)

Also reports, for hard-zero blocks (task-dependent -- see
--hard-zero-blocks), the max |delta| observed across all paths/x, which
should be at or below the noise floor tier's own delta (the 1e-5 /
1e-5-amplitude tier) -- any hard-zero block exceeding the noise floor at
larger amplitudes is a bug, not a result.

Usage:
    python analysis/single_dof_analysis.py \
        --results task_e9_strain/results/e9_strain_results.csv \
        --hard-zero-blocks delta_chem delta_composition \
        --output-dir analysis/out_single_dof
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger("single_dof_analysis")


def shape_fit(xs: np.ndarray, ds: np.ndarray) -> dict:
    """Least-squares fit delta(x) ~ a * x(1-x) (no intercept)."""
    order = np.argsort(xs)
    xs, ds = xs[order], ds[order]
    b = xs * (1.0 - xs)
    denom = float(np.dot(b, b))
    a = float(np.dot(b, ds) / denom) if denom > 0 else 0.0
    resid = ds - a * b
    return {"amplitude": a, "residual_rms": float(np.sqrt(np.mean(resid ** 2)))}


def per_path_shape_fits(df: pd.DataFrame, delta_cols: list[str]) -> pd.DataFrame:
    rows = []
    for pid, g in df.groupby("path_id"):
        xs = g["x"].to_numpy(dtype=float)
        amp = g["amplitude"].iloc[0] if "amplitude" in g.columns else np.nan
        row = {"path_id": pid, "amplitude": amp}
        if "mode" in g.columns:
            row["mode"] = g["mode"].iloc[0]
        for col in delta_cols:
            vals = g[col].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
            mask = ~np.isnan(vals)
            if mask.sum() < 3:
                continue
            fit = shape_fit(xs[mask], vals[mask])
            row[f"{col}_a"] = fit["amplitude"]
            row[f"{col}_resid"] = fit["residual_rms"]
        rows.append(row)
    return pd.DataFrame(rows)


def amplitude_curvature_table(df: pd.DataFrame, delta_cols: list[str]) -> pd.DataFrame:
    """Median/IQR of delta(x=0.5) per (amplitude tier, block)."""
    mid = df[np.isclose(df["x"], 0.5)]
    rows = []
    for amp, g in mid.groupby("amplitude"):
        row = {"amplitude": amp, "n_paths": g["path_id"].nunique()}
        for col in delta_cols:
            vals = g[col].replace([np.inf, -np.inf], np.nan).dropna()
            if len(vals) == 0:
                continue
            row[f"{col}_median"] = vals.median()
            row[f"{col}_q25"] = vals.quantile(0.25)
            row[f"{col}_q75"] = vals.quantile(0.75)
        rows.append(row)
    return pd.DataFrame(rows).sort_values("amplitude")


def linear_regime_radius(curv_table: pd.DataFrame, delta_cols: list[str],
                         threshold: float = 0.05) -> dict[str, float]:
    """Smallest amplitude tier at which median delta(0.5) first exceeds
    ``threshold``. Returns inf if never exceeded within the tested tiers.
    """
    radii = {}
    for col in delta_cols:
        med_col = f"{col}_median"
        if med_col not in curv_table.columns:
            continue
        exceeded = curv_table[curv_table[med_col] > threshold]
        radii[col] = float(exceeded["amplitude"].min()) if len(exceeded) else float("inf")
    return radii


def check_hard_zero_blocks(df: pd.DataFrame, hard_zero_blocks: list[str],
                           noise_floor_amplitude: float = 1e-5) -> None:
    """Log the max |delta| for each hard-zero block, split into the
    noise-floor tier vs. all larger-amplitude tiers.
    """
    if "amplitude" not in df.columns:
        return
    floor = df[df["amplitude"] <= noise_floor_amplitude * 1.5]
    rest = df[df["amplitude"] > noise_floor_amplitude * 1.5]
    for col in hard_zero_blocks:
        if col not in df.columns:
            continue
        floor_max = floor[col].replace([np.inf, -np.inf], np.nan).abs().max()
        rest_max = rest[col].replace([np.inf, -np.inf], np.nan).abs().max()
        flag = " <-- EXCEEDS NOISE FLOOR (bug?)" if (
            pd.notna(rest_max) and pd.notna(floor_max) and rest_max > 10 * floor_max
        ) else ""
        logger.info(f"  hard-zero {col}: floor_max={floor_max:.2e}  "
                    f"rest_max={rest_max:.2e}{flag}")


def main():
    parser = argparse.ArgumentParser(description="Single-DOF experiment analysis")
    parser.add_argument("--results", type=str, nargs="+", required=True)
    parser.add_argument("--hard-zero-blocks", type=str, nargs="*", default=[])
    parser.add_argument("--noise-floor-amplitude", type=float, default=1e-5)
    parser.add_argument("--threshold", type=float, default=0.05,
                        help="delta(0.5) threshold defining the linear regime")
    parser.add_argument("--output-dir", type=str, default="analysis/out_single_dof")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for results_path in args.results:
        df = pd.read_csv(results_path)
        tag = Path(results_path).stem
        delta_cols = [c for c in df.columns if c.startswith("delta_")]
        logger.info(f"=== {tag}: {df['path_id'].nunique()} paths, "
                    f"{len(df)} rows, blocks={delta_cols} ===")

        fits = per_path_shape_fits(df, delta_cols)
        fits.to_csv(out_dir / f"shape_fit_{tag}.csv", index=False)

        curv = amplitude_curvature_table(df, delta_cols)
        curv.to_csv(out_dir / f"amplitude_curvature_{tag}.csv", index=False)
        logger.info(f"  amplitude-curvature table:\n{curv.to_string(index=False)}")

        radii = linear_regime_radius(curv, delta_cols, args.threshold)
        for col, r in radii.items():
            logger.info(f"  linear-regime radius ({col}, thresh={args.threshold}): "
                        f"{r:.4g}")

        if args.hard_zero_blocks:
            check_hard_zero_blocks(df, args.hard_zero_blocks, args.noise_floor_amplitude)

    logger.info(f"Saved shape fits + amplitude-curvature tables to {out_dir}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Diagnostic plots: full-dataset vs locked-10K-subsample distribution overlays
for every E6 benchmark property (paper Sec 4.2, Task 1/2).

For each property in JARVIS_PROPERTIES, plots a density-normalized histogram
of the full 76K dataset against the locked subsample, annotated with the
two-sample KS statistic/p-value from ks_validation.csv (if present) and the
raw valid-row counts (n_full / n_subset). Also emits one combined grid figure
for a quick visual scan across all properties.

Usage:
    python plot_subsample_distributions.py \
        --jarvis-structures data/jarvis_dft_3d_with_structures.csv \
        --jarvis-features data/jarvis_dft_3d_mattervial_features.csv \
        --subsample-dir results \
        --output-dir results/distribution_plots

Writes:
    <output-dir>/<property>.png   (one plot per property)
    <output-dir>/_grid.png        (combined grid of all properties)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.resolve().parents[1] / "benchmarks" / "jarvis"))  # jarvis_evaluation, jarvis_utils
sys.path.insert(0, str(_HERE.resolve().parents[1] / "src"))
# Folder with the JARVIS CSVs (large, kept outside the repository).
_JARVIS_DATA = Path(os.environ.get(
    "XTALDIST_JARVIS_DATA",
    Path(os.environ.get("XTALDIST_EXPERIMENTS", _HERE.resolve().parents[2] / "xtaldist_experiments"))
    / "jarvis_evaluation" / "data"))

from jarvis_evaluation import load_jarvis_data, JARVIS_PROPERTIES

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _load_locked_jids(subsample_dir: Path) -> tuple[set[str], dict]:
    lock_path = subsample_dir / "locked_subset_jids.json"
    if not lock_path.exists():
        raise FileNotFoundError(f"No locked subsample found at {lock_path}. Run build_subsample.py first.")
    with open(lock_path) as f:
        locked = json.load(f)
    return set(locked["jids"]), locked


def _plot_one_property(ax, full_vals: np.ndarray, sub_vals: np.ndarray, prop: str,
                        ks_stat: float | None, ks_p: float | None, n_bins: int = 40):
    if len(full_vals) == 0:
        ax.set_title(f"{prop}\n(no valid data)")
        ax.axis("off")
        return

    lo, hi = np.nanmin(full_vals), np.nanmax(full_vals)
    if lo == hi:
        bins = 1
    else:
        bins = np.linspace(lo, hi, n_bins + 1)

    ax.hist(full_vals, bins=bins, density=True, alpha=0.45, color="tab:blue",
            label=f"Full (n={len(full_vals)})")
    if len(sub_vals) > 0:
        ax.hist(sub_vals, bins=bins, density=True, alpha=0.45, color="tab:orange",
                label=f"Subsample (n={len(sub_vals)})")

    title = prop
    if ks_stat is not None and not (isinstance(ks_stat, float) and math.isnan(ks_stat)):
        flag = "FAIL" if (ks_p is not None and ks_p < 0.05) else "pass"
        title += f"\nKS D={ks_stat:.3f}, p={ks_p:.3g} [{flag}]"
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7)
    ax.tick_params(labelsize=7)


def main():
    parser = argparse.ArgumentParser(description="Plot full vs locked-subsample distributions per E6 property")
    parser.add_argument("--jarvis-structures", type=Path,
                        default=_JARVIS_DATA / "jarvis_dft_3d_with_structures.csv")
    parser.add_argument("--jarvis-features", type=Path,
                        default=_JARVIS_DATA / "jarvis_dft_3d_mattervial_features.csv")
    parser.add_argument("--subsample-dir", type=Path, default=_HERE / "results")
    parser.add_argument("--output-dir", type=Path, default=None,
                         help="Defaults to <subsample-dir>/distribution_plots")
    parser.add_argument("--n-bins", type=int, default=40)
    args = parser.parse_args()

    output_dir = args.output_dir or (args.subsample_dir / "distribution_plots")
    output_dir.mkdir(parents=True, exist_ok=True)

    locked_jids, locked_meta = _load_locked_jids(args.subsample_dir)
    logger.info(f"Locked subsample: {len(locked_jids)} jids "
                f"(min_per_bin={locked_meta.get('min_per_bin')}, "
                f"full_inclusion_threshold={locked_meta.get('full_inclusion_threshold')})")

    logger.info("Loading full JARVIS dataset (this reads the full 76K structures once)...")
    df_full, _ = load_jarvis_data(args.jarvis_structures, args.jarvis_features, test_mode=False)
    df_sub = df_full[df_full["jid"].isin(locked_jids)]
    logger.info(f"Full dataset: {len(df_full)} rows; subsample: {len(df_sub)} rows")

    ks_path = args.subsample_dir / "ks_validation.csv"
    ks_df = pd.read_csv(ks_path).set_index("property") if ks_path.exists() else None

    props = [p for p in JARVIS_PROPERTIES if p in df_full.columns]
    n_cols = 5
    n_rows = math.ceil(len(props) / n_cols)
    fig_grid, axes_grid = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3 * n_rows))
    axes_grid = np.atleast_1d(axes_grid).ravel()

    for i, prop in enumerate(props):
        full_vals = pd.to_numeric(df_full[prop], errors="coerce").dropna().to_numpy()
        sub_vals = pd.to_numeric(df_sub[prop], errors="coerce").dropna().to_numpy()

        ks_stat = ks_p = None
        if ks_df is not None and prop in ks_df.index:
            ks_stat = ks_df.loc[prop, "ks_statistic"]
            ks_p = ks_df.loc[prop, "p_value"]

        # Individual per-property figure.
        fig, ax = plt.subplots(figsize=(6, 4))
        _plot_one_property(ax, full_vals, sub_vals, prop, ks_stat, ks_p, n_bins=args.n_bins)
        fig.tight_layout()
        fig.savefig(output_dir / f"{prop}.png", dpi=150)
        plt.close(fig)

        # Grid panel.
        _plot_one_property(axes_grid[i], full_vals, sub_vals, prop, ks_stat, ks_p, n_bins=args.n_bins)

    for j in range(len(props), len(axes_grid)):
        axes_grid[j].axis("off")

    fig_grid.tight_layout()
    fig_grid.savefig(output_dir / "_grid.png", dpi=150)
    plt.close(fig_grid)

    logger.info(f"Wrote {len(props)} per-property plots + combined grid to {output_dir}")


if __name__ == "__main__":
    main()

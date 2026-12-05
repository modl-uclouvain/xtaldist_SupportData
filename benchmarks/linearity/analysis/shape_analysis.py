#!/usr/bin/env python3
"""
Shape analysis for E9-E11 linearity results.

For every results CSV (late fusion or baseline), per (pair, block):

  Shape fit:  least-squares fit of delta(x) ~ a * x(1-x)
      amplitude a  -> degree of smooth nonlinearity
      RMS residual -> degree of non-smoothness (kinks, spikes)
  Reference:  analytic random-embedding null
      delta_null(x) = sqrt((1 + (1-x)^2 + x^2) / 2)   (~0.87 at x=0.5)
      plus a Monte Carlo band at the block dimension.

Outputs (in --output-dir):
  shape_fit_<tag>.csv       per-(pair, block) fit parameters
  shape_summary.csv         median/IQR of amplitude + residual per (tag, block)
  curves_<tag>.png          median delta(x) per block with IQR band + null
  comparison_<task>.png     per task: delta_total (or single block) median
                            curves for every representation found

Usage:
    python analysis/shape_analysis.py \
        --results task_e9_solid_solution/results/e9_results.csv \
                  task_e9_solid_solution/results/e9_results_random.csv \
                  task_e9_solid_solution/results/e9_results_roost_mpgap.csv \
        --output-dir analysis/out
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

logger = logging.getLogger("shape_analysis")

X_FINE = np.linspace(0.0, 1.0, 101)


def delta_null(x: np.ndarray) -> np.ndarray:
    """Analytic expected delta(x) for i.i.d. random Gaussian embeddings."""
    return np.sqrt((1.0 + (1.0 - x) ** 2 + x ** 2) / 2.0)


def null_mc_band(dim: int, n_sim: int = 2000, seed: int = 0):
    """Monte Carlo [5, 95] percentile band of delta_null at a given dim."""
    rng = np.random.default_rng(seed)
    v0 = rng.standard_normal((n_sim, dim))
    v1 = rng.standard_normal((n_sim, dim))
    vx = rng.standard_normal((n_sim, dim))
    den = np.linalg.norm(v1 - v0, axis=1)
    band_lo, band_hi = [], []
    for x in X_FINE:
        num = np.linalg.norm(vx - ((1 - x) * v0 + x * v1), axis=1)
        d = num / den
        band_lo.append(np.percentile(d, 5))
        band_hi.append(np.percentile(d, 95))
    return np.array(band_lo), np.array(band_hi)


def shape_fit(xs: np.ndarray, ds: np.ndarray) -> dict:
    """Least-squares fit delta(x) ~ a * x(1-x) (no intercept)."""
    order = np.argsort(xs)
    xs, ds = xs[order], ds[order]
    b = xs * (1.0 - xs)
    denom = float(np.dot(b, b))
    a = float(np.dot(b, ds) / denom) if denom > 0 else 0.0
    resid = ds - a * b
    return {
        "amplitude": a,
        "residual_rms": float(np.sqrt(np.mean(resid ** 2))),
        "delta_max": float(ds.max()),
        "peak_x_obs": float(xs[np.argmax(ds)]),
        "n_points": int(len(xs)),
    }


def tag_of(csv_path: Path) -> str:
    """e.g. e9_results.csv -> 'e9/late_fusion'; e9_results_random.csv -> 'e9/random'."""
    m = re.match(r"(e\d+)_results(?:_(\w+))?\.csv", csv_path.name)
    if not m:
        return csv_path.stem
    return f"{m.group(1)}/{m.group(2) or 'late_fusion'}"


def block_dims_for(tag: str) -> dict[str, int]:
    """Dims used for the null MC band (late-fusion/random block layout)."""
    return {"lc_geo": 1, "geo_shape": 40, "chem": 40, "lc_lat": 1,
            "lat_shape": 40, "composition": 832, "roost": 128,
            "orb": 1792}


def analyze_csv(csv_path: Path, output_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    tag = tag_of(csv_path)
    df = pd.read_csv(csv_path)
    delta_cols = [c for c in df.columns if c.startswith("delta_")]
    if not delta_cols:
        logger.warning(f"{csv_path}: no delta_* columns, skipping")
        return pd.DataFrame(), pd.DataFrame()
    # Guard against inf from degenerate endpoint distances
    n_inf = int(np.isinf(df[delta_cols].to_numpy(dtype=float)).sum())
    if n_inf:
        logger.warning(f"{tag}: {n_inf} inf delta values (excluded from stats)")
    df[delta_cols] = df[delta_cols].replace([np.inf, -np.inf], np.nan)

    fit_rows = []
    for pid, grp in df.groupby("pair_id"):
        xs = grp["x"].to_numpy(dtype=float)
        for col in delta_cols:
            ds = grp[col].to_numpy(dtype=float)
            mask = ~np.isnan(ds)
            if mask.sum() < 3:
                continue
            fit = shape_fit(xs[mask], ds[mask])
            fit_rows.append({"tag": tag, "pair_id": pid,
                             "block": col.replace("delta_", ""), **fit})
    fits = pd.DataFrame(fit_rows)
    fits.to_csv(output_dir / f"shape_fit_{tag.replace('/', '_')}.csv", index=False)

    dims = block_dims_for(tag)
    fig, axes = plt.subplots(1, len(delta_cols),
                             figsize=(4 * len(delta_cols), 4), squeeze=False)
    for ax, col in zip(axes[0], delta_cols):
        block = col.replace("delta_", "")
        piv = df.pivot_table(index="x", columns="pair_id", values=col)
        med = piv.median(axis=1)
        q25, q75 = piv.quantile(0.25, axis=1), piv.quantile(0.75, axis=1)
        ax.plot(med.index, med.values, "o-", ms=3, label="median")
        ax.fill_between(q25.index, q25.values, q75.values, alpha=0.3,
                        label="IQR")
        ax.plot(X_FINE, delta_null(X_FINE), "k--", lw=1, label="random null")
        dim = dims.get(block)
        if dim is not None:
            lo, hi = null_mc_band(dim)
            ax.fill_between(X_FINE, lo, hi, color="k", alpha=0.08)
        ax.set_xlabel("x")
        ax.set_ylabel(col)
        ax.set_title(f"{tag}: {block}")
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output_dir / f"curves_{tag.replace('/', '_')}.png", dpi=150)
    plt.close(fig)
    logger.info(f"{tag}: {df['pair_id'].nunique()} pairs, "
                f"{len(delta_cols)} blocks -> {output_dir}")
    return fits, df


REP_LABELS = {
    "late_fusion": "Late Fusion R",
    "random": "Random Null",
    "roost_mpgap": "Roost (MP gap)",
    "roost_oqmd": "Roost (OQMD)",
    "orb": "ORB v3",
}


def _rep_label(rep: str) -> str:
    return REP_LABELS.get(rep, rep)


def comparison_plots(dfs: dict[str, pd.DataFrame], output_dir: Path,
                      fits_all: pd.DataFrame | None = None) -> None:
    """Per task, produce three comparison figures:

    1. Median delta(x) curves for every representation + random null theory.
    2. Box plot of delta(0.5) across pairs for every representation.
    3. Bar chart of median shape-fit amplitude a (degree of nonlinearity).
    """
    tasks: dict[str, dict[str, pd.DataFrame]] = {}
    for tag, df in dfs.items():
        if df.empty:
            continue
        task = tag.split("/")[0]
        tasks.setdefault(task, {})[tag] = df

    for task, tags in tasks.items():
        # --- 1. Median delta(x) curves ---
        fig, ax = plt.subplots(figsize=(7, 5))
        for tag, df in sorted(tags.items()):
            rep = tag.split("/")[1]
            col = "delta_total" if "delta_total" in df.columns else \
                [c for c in df.columns if c.startswith("delta_")][0]
            piv = df.pivot_table(index="x", columns="pair_id", values=col)
            ax.plot(piv.index, piv.median(axis=1), "o-", ms=3,
                    label=_rep_label(rep))
        ax.plot(X_FINE, delta_null(X_FINE), "k--", lw=1,
                label="Random null (theory)")
        ax.set_xlabel("x (interpolation fraction)")
        ax.set_ylabel(r"median $\delta(x)$")
        ax.set_title(f"{task.upper()}: representation comparison")
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(output_dir / f"comparison_{task}.png", dpi=150)
        plt.close(fig)

        # --- 2. Box plot of delta(0.5) ---
        mid_data = []
        for tag, df in sorted(tags.items()):
            rep = tag.split("/")[1]
            col = "delta_total" if "delta_total" in df.columns else \
                [c for c in df.columns if c.startswith("delta_")][0]
            mid = df[df["x"] == 0.5][col].dropna()
            mid_data.append((_rep_label(rep), mid.values))
        if mid_data:
            fig, ax = plt.subplots(figsize=(7, 5))
            positions = range(1, len(mid_data) + 1)
            bp = ax.boxplot([d for _, d in mid_data], positions=positions,
                           widths=0.5, showfliers=True, flierprops={
                               "marker": ".", "markersize": 3, "alpha": 0.5})
            ax.set_xticks(positions)
            ax.set_xticklabels([l for l, _ in mid_data], rotation=20,
                              ha="right", fontsize=9)
            ax.axhline(delta_null(0.5), color="k", ls="--", lw=1,
                       label=f"Random null ({delta_null(0.5):.3f})")
            ax.set_ylabel(r"$\delta(0.5)$")
            ax.set_title(f"{task.upper()}: distribution of $\delta$ at $x=0.5$")
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(output_dir / f"boxplot_delta05_{task}.png", dpi=150)
            plt.close(fig)

        # --- 3. Amplitude bar chart ---
        if fits_all is not None:
            task_fits = fits_all[fits_all["tag"].str.startswith(task + "/")]
            # Use the 'total' block for late-fusion/random, or the single
            # block for baselines
            task_fits = task_fits[
                (task_fits["block"] == "total") |
                (~task_fits["tag"].str.contains("late_fusion|random"))
            ]
            # For reps with multiple blocks, keep only 'total' or the
            # single baseline block
            task_fits = task_fits.sort_values("tag").drop_duplicates(
                "tag", keep="first")
            if not task_fits.empty:
                fig, ax = plt.subplots(figsize=(7, 5))
                labels = []
                amps = []
                errs = []
                for tag, grp in task_fits.groupby("tag"):
                    rep = tag.split("/")[1]
                    labels.append(_rep_label(rep))
                    amps.append(grp["amplitude"].median())
                    errs.append(grp["amplitude"].quantile(0.75)
                                - grp["amplitude"].quantile(0.25))
                x_pos = range(1, len(labels) + 1)
                ax.bar(x_pos, amps, yerr=errs, width=0.5, capsize=4,
                       color="steelblue", edgecolor="k", alpha=0.8)
                ax.set_xticks(x_pos)
                ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
                ax.set_ylabel(r"median amplitude $a$")
                ax.set_title(f"{task.upper()}: shape-fit amplitude "
                            r"$\delta(x) \sim a \cdot x(1-x)$")
                fig.tight_layout()
                fig.savefig(output_dir / f"amplitude_{task}.png", dpi=150)
                plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", nargs="+", required=True,
                        help="Results CSVs (late fusion and/or baselines)")
    parser.add_argument("--output-dir", type=str, default="analysis/out")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_fits, dfs = [], {}
    for csv in args.results:
        fits, df = analyze_csv(Path(csv), output_dir)
        if not fits.empty:
            all_fits.append(fits)
        dfs[tag_of(Path(csv))] = df

    if all_fits:
        fits_all = pd.concat(all_fits, ignore_index=True)
        summary = (fits_all.groupby(["tag", "block"])
                   .agg(n_pairs=("pair_id", "nunique"),
                        amplitude_med=("amplitude", "median"),
                        amplitude_iqr=("amplitude",
                                       lambda v: v.quantile(0.75) - v.quantile(0.25)),
                        residual_med=("residual_rms", "median"),
                        residual_iqr=("residual_rms",
                                      lambda v: v.quantile(0.75) - v.quantile(0.25)),
                        delta_max_med=("delta_max", "median"))
                   .reset_index())
        summary.to_csv(output_dir / "shape_summary.csv", index=False)
        logger.info(f"Summary:\n{summary.to_string(index=False)}")

    comparison_plots(dfs, output_dir,
                     fits_all=pd.concat(all_fits, ignore_index=True)
                     if all_fits else None)


if __name__ == "__main__":
    main()

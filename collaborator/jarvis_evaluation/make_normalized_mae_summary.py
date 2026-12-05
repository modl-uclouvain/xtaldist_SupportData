#!/usr/bin/env python3
"""
Write results/normalized_mae_summary.csv from results/summary_metrics_10k.csv.

For each metric and property, the KNN MAE at k=10 is divided by the sample
standard deviation (ddof=1) of that property over the locked 10K subsample
(non-numeric and missing values dropped). Per metric the file gives the number
of properties with a value, the mean and median of the normalised MAE, and the
mean raw MAE, sorted by mean normalised MAE.

The standard deviations need the JARVIS structures CSV (266 MB, outside the
repository). Its folder is $XTALDIST_JARVIS_DATA, or
$XTALDIST_EXPERIMENTS/jarvis_evaluation/data.

Usage:
    python make_normalized_mae_summary.py [--output results/normalized_mae_summary.csv]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd

_HERE = Path(__file__).resolve().parent
_JARVIS_DATA = Path(os.environ.get(
    "XTALDIST_JARVIS_DATA",
    Path(os.environ.get("XTALDIST_EXPERIMENTS", _HERE.parents[2] / "xtaldist_experiments"))
    / "jarvis_evaluation" / "data"))


def main():
    parser = argparse.ArgumentParser(description="Normalised KNN-MAE summary of the E6 10K sweep")
    parser.add_argument("--summary-csv", type=Path, default=_HERE / "results" / "summary_metrics_10k.csv")
    parser.add_argument("--jarvis-structures", type=Path,
                        default=_JARVIS_DATA / "jarvis_dft_3d_with_structures.csv")
    parser.add_argument("--locked-jids", type=Path, default=_HERE / "data" / "locked_subset_jids.json")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--output", type=Path, default=_HERE / "results" / "normalized_mae_summary.csv")
    args = parser.parse_args()

    summary = pd.read_csv(args.summary_csv)
    summary = summary[summary["k"] == args.k]
    props = sorted(summary["property"].unique())

    jids = set(json.load(open(args.locked_jids))["jids"])
    jarvis = pd.read_csv(args.jarvis_structures, usecols=["jid"] + props, low_memory=False)
    subset = jarvis[jarvis["jid"].isin(jids)]
    std = {p: pd.to_numeric(subset[p], errors="coerce").dropna().std(ddof=1) for p in props}

    summary = summary.assign(norm_mae=summary["knn_mae"] / summary["property"].map(std))
    out = (summary.groupby("metric")
           .agg(n_props=("norm_mae", "count"),
                mean_norm_mae=("norm_mae", "mean"),
                median_norm_mae=("norm_mae", "median"),
                mean_raw_mae=("knn_mae", "mean"))
           .sort_values("mean_norm_mae")
           .reset_index())
    out.to_csv(args.output, index=False)
    print(f"Wrote {args.output} ({len(out)} metrics)")


if __name__ == "__main__":
    main()

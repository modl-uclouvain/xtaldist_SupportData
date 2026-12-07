#!/usr/bin/env python3
"""
Fig 5 (paper Sec 4.2, fig:lambda_landscape):
(a) optimal lambda (w_chem) per JARVIS property, grouped by property type;
(b) optimal fusion mode per property.

Reads results/summary_metrics_10k.csv and renders
fig_lambda_landscape.pdf.

Usage:
    python make_fig_lambda_landscape.py --k 10
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

_HERE = Path(__file__).parent

# Coarse property grouping for panel (a). Extend as needed; unmatched
# properties fall into "other".
PROPERTY_GROUPS = {
    "geometric": {"optb88vdw_total_energy", "ehull", "bulk_modulus_kv", "shear_modulus_gv", "exfoliation_energy"},
    "electronic": {"optb88vdw_bandgap", "mbj_bandgap", "epsx", "epsy", "epsz", "mepsx", "mepsy", "mepsz",
                   "max_efg", "avg_elec_mass", "avg_hole_mass", "spillage"},
    "thermal": {"n-Seebeck", "p-Seebeck", "n-powerfact", "p-powerfact", "slme"},
}


def _group_for(prop: str) -> str:
    for group, props in PROPERTY_GROUPS.items():
        if prop in props:
            return group
    return "other"


_METRIC_RE = re.compile(
    r"xtaldist_(?P<source>[a-z0-9]+)_(?P<fusion>late_fusion|early_fusion|matrix_fingerprint|cross_term)_"
    r"w(?P<w>[0-9.]+)(?:_(?P<norm>linf|l2|l1)_(?P<char_length>none|a0|ellc))?"
)


def parse_metric_name(name: str) -> dict | None:
    m = _METRIC_RE.match(name)
    if not m:
        return None
    d = m.groupdict()
    d["w"] = float(d["w"])
    return d


def main():
    parser = argparse.ArgumentParser(description="Render the E6 lambda/fusion landscape (Fig 5)")
    parser.add_argument("--summary-csv", type=Path, default=_HERE / "results" / "summary_metrics_10k.csv")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--output", type=Path, default=_HERE / "results" / "fig_lambda_landscape.pdf")
    args = parser.parse_args()

    if not args.summary_csv.exists():
        raise FileNotFoundError(
            f"{args.summary_csv} not found. Run run_e6_sweep_10k.py first to generate the 10K summary metrics."
        )

    df = pd.read_csv(args.summary_csv)
    df = df[df["k"] == args.k].copy()

    parsed = df["metric"].apply(parse_metric_name)
    df = df[parsed.notna()].copy()
    parsed_df = pd.DataFrame(list(parsed[parsed.notna()]))
    df = pd.concat([df.reset_index(drop=True), parsed_df.reset_index(drop=True)], axis=1)

    # (a) optimal lambda per property (best knn_mae across w, restricted to
    # late_fusion + a single reference embedding source for readability).
    best_lambda_rows = []
    for prop, group in df[df["fusion"] == "late_fusion"].groupby("property"):
        best = group.loc[group["knn_mae"].idxmin()]
        best_lambda_rows.append({"property": prop, "best_w": best["w"], "group": _group_for(prop)})
    best_lambda_df = pd.DataFrame(best_lambda_rows).sort_values(["group", "best_w"])

    # (b) optimal fusion mode per property (best knn_mae across all fusion modes).
    best_fusion_rows = []
    for prop, group in df.groupby("property"):
        best = group.loc[group["knn_mae"].idxmin()]
        best_fusion_rows.append({"property": prop, "best_fusion": best["fusion"]})
    best_fusion_df = pd.DataFrame(best_fusion_rows)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, max(6.5, 0.28 * len(best_lambda_df))),
                            gridspec_kw={"width_ratios": [2.1, 1.0]})

    colors = {"geometric": "tab:blue", "electronic": "tab:red", "thermal": "tab:green", "other": "tab:gray"}
    axes[0].barh(
        best_lambda_df["property"], best_lambda_df["best_w"],
        color=[colors[g] for g in best_lambda_df["group"]],
    )
    axes[0].set_xlabel(r"Optimal $\lambda$ (w_chem)")
    axes[0].set_title("(a) Optimal chemical weight per property")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()]
    axes[0].legend(handles, colors.keys(), loc="lower right", fontsize=10)

    fusion_counts = best_fusion_df["best_fusion"].value_counts()
    axes[1].bar(fusion_counts.index, fusion_counts.values, color="tab:purple")
    axes[1].set_ylabel("Number of properties")
    axes[1].set_title("(b) Winning fusion mode across properties")
    axes[1].tick_params(axis="x", rotation=30)

    plt.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.output)
    print(f"Wrote {args.output}")

    best_lambda_df.to_csv(args.output.with_name("best_lambda_per_property.csv"), index=False)
    best_fusion_df.to_csv(args.output.with_name("best_fusion_per_property.csv"), index=False)


if __name__ == "__main__":
    main()

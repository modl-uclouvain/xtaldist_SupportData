#!/usr/bin/env python3
"""
Plots for E1 (supercell safety of R). Reads the JSON written by
e1_supercell_safety.py and produces manuscript Fig 2(a)-style figures plus
standalone panels for slides.

Colour scheme: Okabe-Ito colourblind-safe palette.
  with recovery    -> bluish green  #009E73  (works)
  without recovery -> vermillion     #D55E00  (breaks)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator

_HERE = Path(__file__).parent
GREEN = "#009E73"   # with recovery (safe)
VERM = "#D55E00"    # without recovery (broken)
INK = "#222222"
MUTED = "#666666"
GRID = "#DDDDDD"
FLOOR = 1e-17       # log-plot floor for exact zeros / sub-eps values

plt.rcParams.update({
    "font.size": 14, "axes.titlesize": 16, "axes.labelsize": 15,
    "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 13,
    "axes.edgecolor": "#888888", "axes.linewidth": 1.0,
    "figure.dpi": 200, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.family": "DejaVu Sans",
})

SC_LABEL = {"2x1x1": "2×1×1", "2x2x2": "2×2×2", "3x1x1": "3×1×1",
            "random_nondiag": "random\nnon-diagonal"}


def _log10(arr):
    a = np.asarray(arr, float).copy()
    a[a <= FLOOR] = FLOOR
    return np.log10(a)


def _save(fig, out_stem: Path):
    fig.savefig(out_stem.with_suffix(".png"))
    fig.savefig(out_stem.with_suffix(".svg"))
    fig.savefig(out_stem.with_suffix(".pdf"))  # vector, for LaTeX \includegraphics
    plt.close(fig)
    print(f"[plot] wrote {out_stem}.png / .svg / .pdf")


def plot_histogram(res: dict, out: Path):
    """Headline plot: overlaid ΔR histograms, with vs without recovery."""
    dw = _log10(res["raw"]["dR_with"])
    do = _log10(res["raw"]["dR_without"])
    tol = res["config"]["invariance_tol"]

    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    lo = min(dw.min(), do.min()) - 0.8
    hi = max(dw.max(), do.max()) + 0.8
    bins = np.linspace(lo, hi, 60)

    hw, _, _ = ax.hist(dw, bins=bins, color=GREEN, alpha=0.9, label="with recovery  (Algorithm 1 ON)")
    ho, _, _ = ax.hist(do, bins=bins, color=VERM, alpha=0.85, label="without recovery  (Algorithm 1 OFF)")
    ymax = max(hw.max(), ho.max())
    ax.set_ylim(0, ymax * 1.30)  # headroom for annotations

    # blended transform: x in data units, y in axis fraction
    tr = ax.get_xaxis_transform()
    ax.axvline(np.log10(tol), color=INK, ls="--", lw=1.6)
    ax.text(np.log10(tol), 0.55, f"  invariance\n  tolerance $10^{{{int(np.log10(tol))}}}$",
            transform=tr, color=INK, fontsize=11, va="center", ha="left")

    ax.text(dw.mean(), 0.90, "$R$ invariant\n(machine precision)", transform=tr,
            color=GREEN, fontsize=13, ha="center", va="top", fontweight="bold")
    ax.text(do.mean(), 0.90, "$R$ changes with\ncell choice\n→ metric broken", transform=tr,
            color=VERM, fontsize=13, ha="center", va="top", fontweight="bold")

    ax.set_xlabel(r"$\log_{10}\,\|\Delta R\|_\infty$  (crystal vs. its supercell)")
    ax.set_ylabel("count  (structure × supercell pairs)")
    ax.set_title("E1 — Supercell safety of the representation $R$")
    ax.legend(loc="upper center", frameon=False, bbox_to_anchor=(0.5, -0.14), ncol=2)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)

    s = res["summary"]
    box = (f"{s['n_variant_evaluations']} pairs\n"
           f"median $\\|\\Delta R\\|$:\n"
           f"  on  = {s['with_recovery']['median']:.1e}\n"
           f"  off = {s['without_recovery']['median']:.1e}")
    ax.text(0.5, 0.30, box, transform=ax.transAxes, ha="center", va="center",
            color=MUTED, fontsize=11,
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=GRID))
    _save(fig, out)


def plot_per_supercell(res: dict, out: Path):
    """Grouped bars: median ΔR (log) per supercell type, with vs without."""
    pts = res["per_supercell_type"]
    order = ["2x1x1", "2x2x2", "3x1x1", "random_nondiag"]
    order = [o for o in order if o in pts]
    x = np.arange(len(order))
    w = 0.38

    med_with = [max(pts[o]["with"]["median"], FLOOR) for o in order]
    med_wo = [max(pts[o]["without"]["median"], FLOOR) for o in order]
    max_with = [max(pts[o]["with"]["max"], FLOOR) for o in order]

    fig, ax = plt.subplots(figsize=(9, 5.2))
    b1 = ax.bar(x - w / 2, med_wo, w, color=VERM, label="without recovery")
    b2 = ax.bar(x + w / 2, med_with, w, color=GREEN, label="with recovery")
    ax.set_yscale("log")
    ax.axhline(res["config"]["invariance_tol"], color=INK, ls="--", lw=1.4)
    ax.text(len(order) - 0.5, res["config"]["invariance_tol"] * 1.4,
            "tolerance $10^{-8}$", ha="right", color=INK, fontsize=11)

    for xi, mv in zip(x + w / 2, max_with):
        ax.plot([xi, xi], [FLOOR, mv], color=GREEN, lw=0)  # keep autoscale sane

    ax.set_xticks(x)
    ax.set_xticklabels([SC_LABEL[o] for o in order])
    ax.set_ylabel(r"median $\|\Delta R\|_\infty$")
    ax.set_xlabel("supercell type")
    ax.set_title("E1 — Invariance holds for every supercell type")
    ax.legend(loc="center right", frameon=False)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_ylim(FLOOR * 0.3, 100)
    _save(fig, out)


def plot_combined(res: dict, out: Path):
    """Two-panel manuscript figure (Fig 2a): histogram + per-supercell."""
    dw = _log10(res["raw"]["dR_with"])
    do = _log10(res["raw"]["dR_without"])
    tol = res["config"]["invariance_tol"]
    pts = res["per_supercell_type"]
    order = [o for o in ["2x1x1", "2x2x2", "3x1x1", "random_nondiag"] if o in pts]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(15, 5.4))

    lo, hi = min(dw.min(), do.min()) - 0.5, max(dw.max(), do.max()) + 0.5
    bins = np.linspace(lo, hi, 55)
    axL.hist(do, bins=bins, color=VERM, alpha=0.85, label="without recovery")
    axL.hist(dw, bins=bins, color=GREEN, alpha=0.9, label="with recovery")
    axL.axvline(np.log10(tol), color=INK, ls="--", lw=1.5)
    axL.set_xlabel(r"$\log_{10}\,\|\Delta R\|_\infty$")
    axL.set_ylabel("count")
    axL.set_title("(a)  Distribution of $\\|\\Delta R\\|$")
    axL.legend(frameon=False, loc="upper center")
    axL.grid(axis="y", color=GRID, lw=0.8); axL.set_axisbelow(True)

    x = np.arange(len(order)); w = 0.38
    med_with = [max(pts[o]["with"]["median"], FLOOR) for o in order]
    med_wo = [max(pts[o]["without"]["median"], FLOOR) for o in order]
    axR.bar(x - w / 2, med_wo, w, color=VERM, label="without recovery")
    axR.bar(x + w / 2, med_with, w, color=GREEN, label="with recovery")
    axR.set_yscale("log")
    axR.axhline(tol, color=INK, ls="--", lw=1.4)
    axR.set_xticks(x); axR.set_xticklabels([SC_LABEL[o] for o in order])
    axR.set_ylabel(r"median $\|\Delta R\|_\infty$")
    axR.set_title("(b)  By supercell type")
    axR.legend(frameon=False, loc="center right")
    axR.grid(axis="y", color=GRID, lw=0.8); axR.set_axisbelow(True)
    axR.set_ylim(FLOOR * 0.3, 100)

    _save(fig, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path,
                    default=_HERE / "figures" / "e1_supercell_safety_n10000.json")
    ap.add_argument("--figures-dir", type=Path, default=_HERE / "figures")
    args = ap.parse_args()
    res = json.loads(args.json.read_text())
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    plot_histogram(res, args.figures_dir / "e1_hist_deltaR")
    plot_per_supercell(res, args.figures_dir / "e1_per_supercell")
    plot_combined(res, args.figures_dir / "e1_fig2a_combined")


if __name__ == "__main__":
    main()

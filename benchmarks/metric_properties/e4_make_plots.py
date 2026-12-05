#!/usr/bin/env python3
"""
Plots for E4 (species-swap degeneracy). Reads the JSON written by
e4_degeneracy.py and produces the manuscript's Fig. 8 (fig:degeneracy):

  (a) block-attribution heatmap : which block of R separates which pair class
  (b) sigma-count ablation      : resolution rate vs number of Gaussian widths
  (c) separation-margin histogram: distinct vs isometric antistructures

Okabe-Ito colourblind-safe palette, consistent with E1/E2.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

_HERE = Path(__file__).parent

GREEN = "#009E73"
VERM = "#D55E00"
BLUE = "#0072B2"
ORANGE = "#E69F00"
INK = "#222222"
MUTED = "#666666"
GRID = "#DDDDDD"
FLOOR = 1e-18

plt.rcParams.update({
    "font.size": 13, "axes.titlesize": 15, "axes.labelsize": 14,
    "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 11,
    "axes.edgecolor": "#888888", "axes.linewidth": 1.0,
    "figure.dpi": 200, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.family": "DejaVu Sans",
})

BLOCK_LABEL = {
    "geo_shape": "geometric\nAMD",
    "chem": "chemical\nAMD",
    "lat_shape": "lattice\nAMD",
    "gaussian": "Gaussian\nblock",
}


def _save(fig, out_stem: Path):
    for ext in (".png", ".svg", ".pdf"):
        fig.savefig(out_stem.with_suffix(ext))
    plt.close(fig)
    print(f"[plot] wrote {out_stem}.png / .svg / .pdf")


def plot_combined(res: dict, out: Path):
    attr = res["block_attribution"]
    sig = res["sigma_ablation"]
    cls = res["classification"]

    fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(18.0, 5.2))

    # ── (a) block-attribution heatmap ────────────────────────────────────
    blocks = ["geo_shape", "chem", "lat_shape", "gaussian"]
    rows = ["antistructure is a\nDIFFERENT crystal\n(must separate)",
            "antistructure is the\nSAME crystal\n(must NOT separate)"]
    M = np.array([
        [(attr[b]["separates_distinct"] or 0.0) for b in blocks],
        [(attr[b]["separates_isometric"] or 0.0) for b in blocks],
    ])
    # desired: row 0 -> 1 (separate), row 1 -> 0 (do not separate)
    correct = np.array([M[0], 1.0 - M[1]])          # 1 = correct behaviour
    cmap = LinearSegmentedColormap.from_list("rg", [VERM, "#F5F0E6", GREEN])
    axA.imshow(correct, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    axA.set_xticks(range(len(blocks)))
    axA.set_xticklabels([BLOCK_LABEL[b] for b in blocks], fontsize=11)
    axA.set_yticks([0, 1]); axA.set_yticklabels(rows, fontsize=10)
    for i in range(2):
        for j in range(len(blocks)):
            pct = 100 * M[i, j]
            axA.text(j, i, f"{pct:.0f}%", ha="center", va="center",
                     fontsize=13, fontweight="bold",
                     color=INK if 0.15 < correct[i, j] < 0.85 else "white")
    axA.set_title("(a)  Which block separates the pair?\n"
                  "green = correct behaviour, red = wrong", fontsize=13)

    # ── (b) sigma-count ablation ─────────────────────────────────────────
    names = sorted(sig.keys(), key=lambda n: sig[n]["n_sigmas"])
    x = np.arange(len(names))
    rr = [100 * (sig[n]["resolution_rate_distinct"] or 0.0) for n in names]
    fp = [100 * (sig[n]["false_positive_rate_isometric"] or 0.0) for n in names]
    w = 0.38
    axB.bar(x - w / 2, rr, w, color=GREEN, label="resolution rate\n(distinct pairs)")
    axB.bar(x + w / 2, fp, w, color=VERM, label="false-positive rate\n(isometric pairs)")
    for xi, v in zip(x - w / 2, rr):
        axB.text(xi, v + 2, f"{v:.1f}", ha="center", fontsize=10,
                 color=GREEN, fontweight="bold")
    for xi, v in zip(x + w / 2, fp):
        # show enough precision that a sub-0.1% rate is not printed as "0.0"
        lbl = "0" if v == 0 else (f"{v:.1f}" if v >= 0.1 else f"{v:.3f}")
        axB.text(xi, v + 2, lbl, ha="center", fontsize=10,
                 color=VERM, fontweight="bold")
    axB.axhline(100, color=INK, ls="--", lw=1.2)
    axB.set_xticks(x)
    axB.set_xticklabels([f"{sig[n]['n_sigmas']} σ" for n in names])
    axB.set_xlabel("number of Gaussian reference widths")
    axB.set_ylabel("rate  (%)")
    axB.set_ylim(0, 118)
    axB.set_title("(b)  σ-count ablation")
    axB.legend(frameon=False, fontsize=9, loc="center right")
    axB.grid(axis="y", color=GRID, lw=0.8); axB.set_axisbelow(True)

    # ── (c) separation-margin distributions ──────────────────────────────
    md = res["sigma_ablation"]["5"]["margin_distinct"]
    mi = res["sigma_ablation"]["5"]["margin_isometric"]
    raw = res.get("margins_raw")
    if raw:
        dd = np.array([max(v, FLOOR) for v in raw["distinct"]], float)
        ii = np.array([max(v, FLOOR) for v in raw["isometric"]], float)
        lo = np.log10(min(dd.min(), ii.min())) - 0.5
        hi = np.log10(max(dd.max(), ii.max())) + 0.5
        bins = np.linspace(lo, hi, 55)
        h1, _, _ = axC.hist(np.log10(ii), bins=bins, color=GREEN, alpha=0.85,
                            label=f"same crystal (n={len(ii):,})")
        h2, _, _ = axC.hist(np.log10(dd), bins=bins, color=VERM, alpha=0.8,
                            label=f"different crystal (n={len(dd):,})")
        axC.set_ylim(0, max(h1.max(), h2.max()) * 1.32)
        axC.axvline(np.log10(res["resolve_tol"]), color=INK, ls="--", lw=1.4)
        axC.text(np.log10(res["resolve_tol"]), 0.62, "  resolution\n  threshold",
                 transform=axC.get_xaxis_transform(), fontsize=9, color=INK,
                 va="top", ha="left")
        axC.set_xlabel(r"$\log_{10}$ Gaussian-block separation margin")
        axC.set_ylabel("number of antistructure pairs")
        axC.legend(frameon=False, fontsize=10, loc="upper left")
    else:
        # fall back to a summary bar if raw margins were not stored
        axC.bar([0, 1], [max(mi.get("median", FLOOR), FLOOR),
                         max(md.get("median", FLOOR), FLOOR)],
                color=[GREEN, VERM], width=0.6)
        axC.set_yscale("log")
        axC.set_xticks([0, 1]); axC.set_xticklabels(["same\ncrystal", "different\ncrystal"])
        axC.set_ylabel("median separation margin")
    axC.set_title("(c)  Separation margins (5 σ)")
    axC.grid(axis="y", color=GRID, lw=0.8); axC.set_axisbelow(True)

    fig.subplots_adjust(wspace=0.34)
    _save(fig, out)


def plot_margins(res: dict, out: Path):
    """Standalone margin histogram (larger, for slides)."""
    raw = res.get("margins_raw")
    if not raw:
        return
    dd = np.array([max(v, FLOOR) for v in raw["distinct"]], float)
    ii = np.array([max(v, FLOOR) for v in raw["isometric"]], float)
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    lo = np.log10(min(dd.min(), ii.min())) - 0.5
    hi = np.log10(max(dd.max(), ii.max())) + 0.5
    bins = np.linspace(lo, hi, 60)
    ax.hist(np.log10(ii), bins=bins, color=GREEN, alpha=0.85,
            label=f"antistructure is the SAME crystal (n={len(ii)})")
    ax.hist(np.log10(dd), bins=bins, color=VERM, alpha=0.8,
            label=f"antistructure is a DIFFERENT crystal (n={len(dd)})")
    ax.axvline(np.log10(res["resolve_tol"]), color=INK, ls="--", lw=1.5)
    ax.set_xlabel(r"$\log_{10}$ Gaussian-block separation margin")
    ax.set_ylabel("number of antistructure pairs")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    _save(fig, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, default=_HERE / "figures" / "e4_degeneracy.json")
    ap.add_argument("--figures-dir", type=Path, default=_HERE / "figures")
    args = ap.parse_args()
    res = json.loads(args.json.read_text())
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    plot_combined(res, args.figures_dir / "e4_degeneracy_combined")
    plot_margins(res, args.figures_dir / "e4_margins")


if __name__ == "__main__":
    main()

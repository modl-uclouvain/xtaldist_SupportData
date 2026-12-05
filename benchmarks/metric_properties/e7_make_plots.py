#!/usr/bin/env python3
"""
Plots for E7 (well-posed polymorph tasks). Reads the JSON written by
e7_polymorph.py and produces the manuscript's Fig. 6 (fig:polymorph):

  (a) T1 near-duplicate detection : precision-recall curves for canonical R,
      geometry-only AMD and the XRD (d_hkl) distance
  (b) T2 E_hull correlation       : distance-to-ground-state vs dE_hull scatter
  (c) T3 retrieval                : MRR / top-1 / top-10 vs perturbation

Plus a standalone per-block average-precision bar chart (which block of R
carries the near-duplicate signal).

Okabe-Ito colourblind-safe palette, consistent with E1/E2/E4.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_HERE = Path(__file__).parent

BLUE = "#0072B2"     # canonical R
ORANGE = "#E69F00"   # geometry-only AMD
PURPLE = "#CC79A7"   # XRD
GREEN = "#009E73"
VERM = "#D55E00"
INK = "#222222"
MUTED = "#666666"
GRID = "#DDDDDD"

plt.rcParams.update({
    "font.size": 13, "axes.titlesize": 15, "axes.labelsize": 14,
    "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 11,
    "axes.edgecolor": "#888888", "axes.linewidth": 1.0,
    "figure.dpi": 200, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.family": "DejaVu Sans",
})

SERIES = [("d_R", "canonical $R$", BLUE),
          ("d_geo", "geometry-only AMD", ORANGE),
          ("d_XRD", "XRD ($d_{hkl}$)", PURPLE)]

BLOCK_LABEL = {"block_geo_shape": "geometric\nAMD",
               "block_chem_on": "chemical\nAMD",
               "block_lat_shape": "lattice\nAMD",
               "block_gaussian": "Gaussian\nblock"}


def _save(fig, stem: Path):
    for ext in (".png", ".svg", ".pdf"):
        fig.savefig(stem.with_suffix(ext))
    plt.close(fig)
    print(f"[plot] wrote {stem}.png / .svg / .pdf")


def _panel_pr(ax, t1, label="a"):
    for key, label_s, col in SERIES:
        m = t1["metrics"][key]
        r = np.asarray(m["curve"]["recall"], float)
        p = np.asarray(m["curve"]["precision"], float)
        ax.plot(r, p, "-", color=col, lw=2.4,
                label=f"{label_s}  (AP={m['average_precision']:.3f})")
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.05)
    ax.set_title(f"({label})  Near-duplicate detection")
    ax.legend(frameon=False, loc="lower left", fontsize=10)
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)


def _panel_ehull(ax, t2):
    x = np.asarray(t2["scatter"]["d_to_gs"], float)
    y = np.asarray(t2["scatter"]["dE_hull"], float) * 1000.0   # meV/atom
    ax.plot(x, y, "o", ms=3.0, color=BLUE, alpha=0.28,
            markeredgewidth=0)
    # running median to show the trend without implying a linear fit
    if x.size > 40:
        q = np.quantile(x, np.linspace(0, 1, 11))
        cx, cy = [], []
        for a, b in zip(q[:-1], q[1:]):
            m = (x >= a) & (x <= b)
            if m.sum() > 3:
                cx.append(np.median(x[m])); cy.append(np.median(y[m]))
        ax.plot(cx, cy, "-o", color=VERM, lw=2.2, ms=5, label="running median")
        ax.legend(frameon=False, loc="lower right", fontsize=10)
    ax.set_xlabel(r"$R$-distance to ground state")
    ax.set_ylabel(r"$\Delta E_{\mathrm{hull}}$  (meV/atom)")
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)


def _panel_retrieval(ax, t3, label="c"):
    lv = list(t3["per_level"].values())
    x = np.arange(len(lv))
    mrr = [v["MRR"] for v in lv]
    t1r = [100 * v["top1"] for v in lv]
    t10 = [100 * v["top10"] for v in lv]
    ax.plot(x, t10, "-o", color=GREEN, lw=2.4, ms=7, label="top-10 (%)")
    ax.plot(x, t1r, "-s", color=BLUE, lw=2.4, ms=7, label="top-1 (%)")
    ax.plot(x, [100 * m for m in mrr], "-^", color=VERM, lw=2.4, ms=7,
            label="MRR × 100")
    ax.set_xticks(x)
    ax.set_xticklabels([("unperturbed" if (v["sigma_lat"] == 0 and v["sigma_pos"] == 0)
                         else f"{v['sigma_lat']:g} / {v['sigma_pos']:g}")
                        for v in lv], fontsize=10)
    ax.set_xlabel(r"perturbation  $\sigma_{\mathrm{lat}}$ / $\sigma_{\mathrm{pos}}$ (Å)")
    ax.set_ylabel("retrieval performance")
    ax.set_ylim(0, 108)
    ax.set_title(f"({label})  Retrieval vs {t3['db_size']:,} structures")
    ax.legend(frameon=False, loc="lower left", fontsize=10)
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)


def plot_combined(res: dict, out: Path):
    have = [k for k in ("t1", "t2", "t3") if k in res]
    fig, axes = plt.subplots(1, len(have), figsize=(6.0 * len(have), 5.3))
    if len(have) == 1:
        axes = [axes]
    for ax, key in zip(axes, have):
        if key == "t1":
            _panel_pr(ax, res["t1"])
        elif key == "t2":
            _panel_ehull(ax, res["t2"])
        else:
            _panel_retrieval(ax, res["t3"])

    fig.subplots_adjust(wspace=0.30)
    _save(fig, out)


def plot_main(res: dict, out: Path):
    """Two-panel main-text figure: (a) near-duplicate detection, (b) retrieval."""
    panels = [(k, res[k]) for k in ("t1", "t3") if k in res]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(6.0 * len(panels), 5.3))
    if len(panels) == 1:
        axes = [axes]
    labels = ("a", "b")
    for ax, (key, _), lbl in zip(axes, panels, labels):
        if key == "t1":
            _panel_pr(ax, res["t1"], label=lbl)
        else:
            _panel_retrieval(ax, res["t3"], label=lbl)
    fig.subplots_adjust(wspace=0.30)
    _save(fig, out)


def plot_ehull(res: dict, out: Path):
    """Standalone energy-above-hull scatter (supplementary)."""
    if "t2" not in res:
        return
    fig, ax = plt.subplots(figsize=(7.0, 5.3))
    _panel_ehull(ax, res["t2"])
    fig.subplots_adjust(wspace=0.30)
    _save(fig, out)


def plot_block_ap(res: dict, out: Path):
    """Which block of R carries the near-duplicate signal?"""
    if "t1" not in res:
        return
    m = res["t1"]["metrics"]
    keys = [k for k in BLOCK_LABEL if k in m]
    if not keys:
        return
    aps = [m[k]["average_precision"] for k in keys]
    order = np.argsort(aps)[::-1]
    keys = [keys[i] for i in order]; aps = [aps[i] for i in order]
    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    bars = ax.bar(range(len(keys)), aps, color=BLUE, width=0.62)
    ax.axhline(m["d_R"]["average_precision"], color=GREEN, ls="--", lw=2.0,
               label=f"canonical $R$ (all blocks) = {m['d_R']['average_precision']:.3f}")
    ax.axhline(m["d_XRD"]["average_precision"], color=PURPLE, ls=":", lw=2.0,
               label=f"XRD baseline = {m['d_XRD']['average_precision']:.3f}")
    for b, v in zip(bars, aps):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}",
                ha="center", fontsize=11, fontweight="bold", color=INK)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([BLOCK_LABEL[k] for k in keys])
    ax.set_ylabel("average precision")
    ax.set_ylim(0, 1.10)
    ax.legend(frameon=False, loc="lower right", fontsize=10)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    _save(fig, out)


BASE_STYLE = {                      # (label, colour) for the extended baselines
    "d_R":      ("canonical $R$",        "#0072B2"),
    "d_CM":     ("Coulomb matrix",       "#D55E00"),
    "d_geo":    ("AMD (geometry)",       "#E69F00"),
    "d_SOAP":   ("SOAP",                 "#009E73"),
    "d_XRD":    ("XRD ($d_{hkl}$)",      "#CC79A7"),
    "d_random": ("random null",          "#999999"),
}
INVARIANT_TOL = 1e-8


def plot_baselines(res: dict, out: Path):
    """Extended baseline comparison + the supercell-invariance audit."""
    M = res["metrics_all_pairs"]
    ia = res.get("invariance_audit")
    order = sorted(BASE_STYLE, key=lambda b: -M[b]["average_precision"])

    ncol = 3 if ia else 2
    fig, axes = plt.subplots(1, ncol, figsize=(6.0 * ncol, 5.4))

    # (a) precision-recall
    ax = axes[0]
    for b in order:
        lab, col = BASE_STYLE[b]
        c = M[b]["curve"]
        ax.plot(c["recall"], c["precision"], color=col, lw=2.2,
                ls=":" if b == "d_random" else "-",
                label=f"{lab}  (AP={M[b]['average_precision']:.3f})")
    ax.axhline(res["positive_prevalence"], color=INK, ls="--", lw=1.2)
    ax.text(0.02, res["positive_prevalence"] + 0.02, "chance", fontsize=9, color=INK)
    ax.set_xlabel("recall"); ax.set_ylabel("precision")
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.05)
    ax.set_title("(a)  Near-duplicate detection")
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)

    # worst case over BOTH supercell types: an anisotropic 2x1x1 is the harder
    # test, and XRD passes 2x2x2 (uniform scaling cancels) while failing 2x1x1.
    worst = {}
    if ia:
        for b in BASE_STYLE:
            vs = [ia["by_supercell"][v][b]["median"] for v in ("2x1x1", "2x2x2")
                  if ia["by_supercell"][v][b]["median"] is not None]
            worst[b] = max(vs) if vs else None
    inv = {b: (worst.get(b) is not None and worst[b] < INVARIANT_TOL)
           for b in BASE_STYLE}

    # (b) average precision, marked by whether the descriptor is a valid metric
    ax = axes[1]
    y = np.arange(len(order))[::-1]
    aps = [M[b]["average_precision"] for b in order]
    ax.barh(y, aps, color=[BASE_STYLE[b][1] for b in order], height=0.62)
    for yi, b, a in zip(y, order, aps):
        mark = ("  ✓" if inv[b] else "  ✗") if ia else ""
        ax.text(a + 0.012, yi, f"{a:.3f}{mark}", va="center", fontsize=11,
                color=INK if (not ia or inv[b]) else VERM,
                fontweight="bold" if (ia and not inv[b]) else "normal")
    ax.axvline(res["positive_prevalence"], color=INK, ls="--", lw=1.2)
    ax.text(res["positive_prevalence"], -0.75, "chance", fontsize=9,
            color=INK, ha="center")
    ax.set_yticks(y); ax.set_yticklabels([BASE_STYLE[b][0] for b in order])
    ax.set_xlabel("average precision"); ax.set_xlim(0, 1.18)
    ax.set_title("(b)  Ranking quality\n✓ = supercell-safe, ✗ = not", fontsize=13)
    ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)

    # (c) invariance audit -- worst case over both supercells
    if ia:
        ax = axes[2]
        FLOOR = 1e-17
        vals = [max(worst[b] or 0.0, FLOOR) for b in order]
        ax.barh(y, vals, color=[BASE_STYLE[b][1] for b in order], height=0.62)
        ax.set_xscale("log")
        ax.axvline(INVARIANT_TOL, color=INK, ls="--", lw=1.4)
        for yi, b, v in zip(y, order, vals):
            if not inv[b]:
                ax.text(v * 2.2, yi, "FAILS", va="center", fontsize=10,
                        color=VERM, fontweight="bold")
        ax.set_yticks(y); ax.set_yticklabels([])      # shares (b)'s labels
        ax.set_xlabel("distance from a crystal to a supercell\n"
                      "of itself, worst of 2×1×1 / 2×2×2  (must be 0)")
        ax.set_xlim(FLOOR * 0.2, 1e9)
        ax.set_title("(c)  Is it a valid crystal metric?", fontsize=13)
        ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)

    fig.subplots_adjust(wspace=0.30)
    _save(fig, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, default=_HERE / "figures" / "e7_polymorph.json")
    ap.add_argument("--baselines-json", type=Path,
                    default=_HERE / "figures" / "e7_baselines.json")
    ap.add_argument("--figures-dir", type=Path, default=_HERE / "figures")
    args = ap.parse_args()
    res = json.loads(args.json.read_text())
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    plot_combined(res, args.figures_dir / "e7_polymorph_combined")
    plot_main(res, args.figures_dir / "e7_polymorph_main")
    plot_ehull(res, args.figures_dir / "e7_ehull")
    plot_block_ap(res, args.figures_dir / "e7_block_ap")
    if args.baselines_json.exists():
        plot_baselines(json.loads(args.baselines_json.read_text()),
                       args.figures_dir / "e7_baselines")


if __name__ == "__main__":
    main()

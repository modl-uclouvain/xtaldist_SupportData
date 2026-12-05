#!/usr/bin/env python3
"""
Plots for E2 (continuity / Lipschitz behaviour of R). Reads the JSON written by
e2_continuity.py.

Colour scheme: Okabe-Ito colourblind-safe palette, consistent with E1.
  invariant / good behaviour -> bluish green #009E73
  problem / discontinuity    -> vermillion   #D55E00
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

GREEN = "#009E73"   # invariant / continuous
BLUE = "#0072B2"    # geometry
ORANGE = "#E69F00"  # chemical, corrected
VERM = "#D55E00"    # chemical, uncorrected (the problem)
PURPLE = "#CC79A7"  # gaussian
INK = "#222222"
MUTED = "#666666"
GRID = "#DDDDDD"
FLOOR = 1e-18       # log-plot floor for exact zeros

plt.rcParams.update({
    "font.size": 13, "axes.titlesize": 15, "axes.labelsize": 14,
    "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 11,
    "axes.edgecolor": "#888888", "axes.linewidth": 1.0,
    "figure.dpi": 200, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.family": "DejaVu Sans",
})

# display label, colour, linestyle
BLOCK_STYLE = {
    "lc_geo":    ("scale $\\ell_c$ (crystal)", GREEN, "-"),
    "lc_lat":    ("scale $a_{\\mathrm{lat}}$ (lattice)", GREEN, "--"),
    "lat_shape": ("lattice shape", GREEN, ":"),
    "geo_shape": ("geometry shape", BLUE, "-"),
    "chem_on":   ("chemical (averaging ON)", ORANGE, "-"),
    "chem_off":  ("chemical (averaging OFF)", VERM, "-"),
    "gaussian":  ("Gaussian block", PURPLE, "-"),
}


def _save(fig, out_stem: Path):
    for ext in (".png", ".svg", ".pdf"):
        fig.savefig(out_stem.with_suffix(ext))
    plt.close(fig)
    print(f"[plot] wrote {out_stem}.png / .svg / .pdf")


def _series(store, block, field):
    keys = sorted(store.keys(), key=float)
    eps = np.array([store[k]["eps"] for k in keys], float)
    val = np.array([store[k][block][field] for k in keys], float)
    return eps, val


def _plot_blocks(ax, store, blocks, field, floor_zeros=True):
    for b in blocks:
        if b not in store[next(iter(store))]:
            continue
        label, col, ls = BLOCK_STYLE.get(b, (b, INK, "-"))
        eps, val = _series(store, b, field)
        v = val.copy()
        if floor_zeros:
            v[v <= 0] = FLOOR
        ax.plot(eps, v, ls, color=col, marker="o", ms=4, lw=2, label=label)


#: blocks that come out identically zero -- annotated, not plotted at a fake floor
_INVARIANT = ("lc_geo", "lc_lat", "lat_shape")


def _is_all_zero(store, block):
    _, v = _series(store, block, "median_abs")
    return bool(np.all(v == 0))


def plot_lipschitz(res, out: Path):
    """Headline: per-block ||dR||/eps vs eps. Flat = Lipschitz; rising = jump."""
    store = res["task_A_B_perturbation"]["overall"]
    blocks = res["task_A_B_perturbation"]["blocks"]
    gauss = res.get("task_A_gaussian")

    zero_blocks = [b for b in _INVARIANT if b in blocks and _is_all_zero(store, b)]
    live = [b for b in blocks if b not in zero_blocks]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(14.5, 5.4))

    # -- left: the ratio (as the manuscript specifies) --
    _plot_blocks(axL, store, live, "median_ratio", floor_zeros=False)
    if gauss:
        eps, val = _series(gauss["overall"], "gaussian", "median_ratio")
        axL.plot(eps, val, "-", color=PURPLE, marker="o", ms=4, lw=2,
                 label=BLOCK_STYLE["gaussian"][0])
    axL.set_xscale("log"); axL.set_yscale("log")
    axL.set_xlabel(r"fractional perturbation $\varepsilon$")
    axL.set_ylabel(r"median $\|\Delta R_{\mathrm{block}}\|_\infty\,/\,\varepsilon$")
    axL.set_title("(a)  Lipschitz ratio per block")
    axL.grid(color=GRID, lw=0.8); axL.set_axisbelow(True)
    axL.legend(frameon=False, fontsize=10, loc="lower left")
    axL.text(0.03, 0.97, "flat → Lipschitz          rising as ε→0 → jump",
             transform=axL.transAxes, va="top", fontsize=10, color=MUTED, style="italic")

    # -- right: raw magnitude, where the slope tells the story --
    _plot_blocks(axR, store, live, "median_abs", floor_zeros=False)
    if gauss:
        eps, val = _series(gauss["overall"], "gaussian", "median_abs")
        axR.plot(eps, val, "-", color=PURPLE, marker="o", ms=4, lw=2,
                 label=BLOCK_STYLE["gaussian"][0])
    eps, geo = _series(store, "geo_shape", "median_abs")
    guide = geo[0] * (eps / eps[0])          # slope-1 reference through the first point
    axR.plot(eps, guide, "--", color=INK, lw=1.2, alpha=0.6)
    axR.text(eps[-3], guide[-3] * 0.35, "slope 1\n(Lipschitz)", fontsize=9,
             color=INK, ha="center")
    axR.set_xscale("log"); axR.set_yscale("log")
    axR.set_xlabel(r"fractional perturbation $\varepsilon$")
    axR.set_ylabel(r"median $\|\Delta R_{\mathrm{block}}\|_\infty$")
    axR.set_title("(b)  Absolute change per block")
    axR.grid(color=GRID, lw=0.8); axR.set_axisbelow(True)
    axR.legend(frameon=False, fontsize=9, loc="upper left")

    _save(fig, out)


def plot_multiplicity(res, out: Path):
    """Task B: chemical block before/after averaging, split by symmetry."""
    by = res["task_A_B_perturbation"]["by_symmetry"]
    iso = res["task_B_isometry_control"]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))
    for ax, sym, title in zip(axes[:2], ("high", "low"),
                              ("(a)  High-symmetry crystals",
                               "(b)  Low-symmetry crystals")):
        store = by.get(sym) or {}
        if not store:
            ax.text(0.5, 0.5, "no structures", ha="center", transform=ax.transAxes)
            continue
        for b, lbl in (("chem_off", "averaging OFF"), ("chem_on", "averaging ON")):
            eps, val = _series(store, b, "median_abs")
            v = val.copy(); v[v <= 0] = FLOOR
            col = VERM if b == "chem_off" else ORANGE
            ax.plot(eps, v, "-o", color=col, ms=4, lw=2, label=lbl)
        eps, _ = _series(store, "chem_on", "median_abs")
        ax.plot(eps, eps * 20, "-", color=INK, lw=1, alpha=0.4)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(r"$\varepsilon$")
        ax.set_ylabel(r"median $\|\Delta \mathrm{AMD}_{\mathrm{chem}}\|_\infty$")
        ax.set_title(title)
        ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.legend(frameon=False)

    # -- isometry control bar --
    ax = axes[2]
    vals = [max(iso["max_off"], FLOOR), max(iso["max_on"], FLOOR)]
    ax.bar([0, 1], vals, color=[VERM, ORANGE], width=0.6)
    ax.set_yscale("log")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["averaging\nOFF", "averaging\nON"])
    ax.set_ylabel(r"max $|\Delta \mathrm{AMD}_{\mathrm{chem}}|$ under isometry")
    ax.set_title("(c)  Isometry control (perovskites)")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.text(0, vals[0] * 1.6, f"{iso['max_off']:.3f}", ha="center", color=VERM,
            fontweight="bold")
    ax.text(1, vals[1] * 1.6, "0 (exact)" if iso["max_on"] == 0 else f"{iso['max_on']:.1e}",
            ha="center", color=ORANGE, fontweight="bold")

    # reduction achieved by the correction at the smallest eps, per symmetry class
    fig.subplots_adjust(wspace=0.32)
    _save(fig, out)


def plot_dilation(res, out: Path):
    """Task C: scale/shape split under uniform strain."""
    tab = res["task_C_dilation"]["table"]
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(14.5, 5.2))

    for norm, mark in (("a0", "o"), ("Lc", "s")):
        rows = sorted([v for v in tab.values() if v["norm"] == norm],
                      key=lambda r: r["eta"])
        eta = np.array([r["eta"] for r in rows]) * 100
        for field, col, lbl in (("d_crystal_shape", BLUE, "crystal shape"),
                                ("d_lattice_shape", GREEN, "lattice shape")):
            v = np.array([max(r[field]["max"], FLOOR) for r in rows])
            axL.plot(eta, v, mark + "-", color=col, ms=5, lw=1.6,
                     alpha=1.0 if norm == "a0" else 0.55,
                     label=f"{lbl} ({norm})")
        for field, col, lbl in (("track_err_crystal", BLUE, "crystal scale"),
                                ("track_err_lattice", GREEN, "lattice scale")):
            v = np.array([max(r[field]["max"], FLOOR) for r in rows])
            axR.plot(eta, v, mark + "-", color=col, ms=5, lw=1.6,
                     alpha=1.0 if norm == "a0" else 0.55,
                     label=f"{lbl} ({norm})")

    for ax, ttl, ylab in (
            (axL, "(a)  Normalised shape blocks are invariant",
             r"max $\|\Delta$ shape block$\|_\infty$"),
            (axR, "(b)  Scale scalars track the strain exactly",
             r"max $|s(\eta)/((1{+}\eta)s_0) - 1|$")):
        ax.axhline(1e-14, color=INK, ls="--", lw=1.2)
        ax.text(0.98, 3e-15, "$10^{-14}$ (machine precision)",
                transform=ax.get_yaxis_transform(), ha="right", va="top",
                fontsize=10, color=INK)
        ax.set_yscale("log"); ax.set_ylim(1e-18, 1e-8)
        ax.set_xlabel(r"hydrostatic strain $\eta$  (%)")
        ax.set_ylabel(ylab); ax.set_title(ttl)
        ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=9, ncol=2)

    _save(fig, out)


def plot_combined(res, out: Path):
    """Three-panel manuscript figure: (a) Lipschitz ratio, (b) absolute change,
    (c) dilation invariance. Panel letters map 1:1 onto the paper's caption."""
    store = res["task_A_B_perturbation"]["overall"]
    blocks = res["task_A_B_perturbation"]["blocks"]
    gauss = res.get("task_A_gaussian")
    dil = res["task_C_dilation"]

    zero_blocks = [b for b in _INVARIANT if b in blocks and _is_all_zero(store, b)]
    live = [b for b in blocks if b not in zero_blocks]

    fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(18.5, 5.0))

    # (a) Lipschitz ratio
    _plot_blocks(axA, store, live, "median_ratio", floor_zeros=False)
    if gauss:
        eps, val = _series(gauss["overall"], "gaussian", "median_ratio")
        axA.plot(eps, val, "-o", color=PURPLE, ms=4, lw=2,
                 label=BLOCK_STYLE["gaussian"][0])
    axA.set_xscale("log"); axA.set_yscale("log")
    axA.set_xlabel(r"fractional perturbation $\varepsilon$")
    axA.set_ylabel(r"median $\|\Delta R_{\mathrm{block}}\|_\infty / \varepsilon$")
    axA.set_title("(a)  Lipschitz ratio per block")
    axA.grid(color=GRID, lw=0.8); axA.set_axisbelow(True)
    axA.legend(frameon=False, fontsize=9, loc="lower left")
    axA.text(0.03, 0.97, "flat → Lipschitz;  rising as ε→0 → jump",
             transform=axA.transAxes, va="top", fontsize=9, color=MUTED, style="italic")

    # (b) absolute change with slope-1 reference
    _plot_blocks(axB, store, live, "median_abs", floor_zeros=False)
    if gauss:
        eps, val = _series(gauss["overall"], "gaussian", "median_abs")
        axB.plot(eps, val, "-o", color=PURPLE, ms=4, lw=2,
                 label=BLOCK_STYLE["gaussian"][0])
    eps, geo = _series(store, "geo_shape", "median_abs")
    guide = geo[0] * (eps / eps[0])
    axB.plot(eps, guide, "--", color=INK, lw=1.2, alpha=0.6)
    axB.text(eps[-3], guide[-3] * 0.3, "slope 1", fontsize=9, color=INK, ha="center")
    axB.set_xscale("log"); axB.set_yscale("log")
    axB.set_xlabel(r"fractional perturbation $\varepsilon$")
    axB.set_ylabel(r"median $\|\Delta R_{\mathrm{block}}\|_\infty$")
    axB.set_title("(b)  Absolute change per block")
    axB.grid(color=GRID, lw=0.8); axB.set_axisbelow(True)

    # (c) dilation: shape invariance and scale tracking together
    for norm, mark, al in (("a0", "o", 1.0), ("Lc", "s", 0.5)):
        rows = sorted([v for v in dil["table"].values() if v["norm"] == norm],
                      key=lambda r: r["eta"])
        eta = np.array([r["eta"] for r in rows]) * 100
        for field, col, lbl in (("d_crystal_shape", BLUE, "crystal shape"),
                                ("d_lattice_shape", GREEN, "lattice shape"),
                                ("track_err_crystal", ORANGE, "scale tracking")):
            v = np.array([max(r[field]["max"], FLOOR) for r in rows])
            axC.plot(eta, v, mark + "-", color=col, ms=5, lw=1.6, alpha=al,
                     label=f"{lbl} ({norm})")
    axC.axhline(1e-14, color=INK, ls="--", lw=1.2)
    axC.text(0.98, 3e-15, "$10^{-14}$", transform=axC.get_yaxis_transform(),
             ha="right", va="top", fontsize=10, color=INK)
    axC.set_yscale("log"); axC.set_ylim(1e-18, 1e-8)
    axC.set_xlabel(r"hydrostatic strain $\eta$  (%)")
    axC.set_ylabel("max deviation")
    axC.set_title("(c)  Dilation: exact scale/shape split")
    axC.grid(color=GRID, lw=0.8); axC.set_axisbelow(True)
    axC.legend(frameon=False, fontsize=8, ncol=2, loc="upper center")

    fig.subplots_adjust(wspace=0.28)
    _save(fig, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, default=_HERE / "figures" / "e2_continuity.json")
    ap.add_argument("--figures-dir", type=Path, default=_HERE / "figures")
    args = ap.parse_args()
    res = json.loads(args.json.read_text())
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    plot_lipschitz(res, args.figures_dir / "e2_lipschitz")
    plot_multiplicity(res, args.figures_dir / "e2_multiplicity")
    plot_dilation(res, args.figures_dir / "e2_dilation")
    plot_combined(res, args.figures_dir / "e2_continuity_combined")


if __name__ == "__main__":
    main()

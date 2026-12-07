#!/usr/bin/env python3
"""Figure fig:inversion (paper_v5): inversion of R_ext to the crystal.

(a) Decoder schematic: the R_ext blocks (k = 50 layout, 187 dims) and the
    stage that reads each of them.
(b) Reconstruction success against the atom count N (50 test structures per
    N), read from the result files cited by the Table tab:recon_by_n claims
    and by the retrieval-baseline claims in reproducibility/claims.toml:

    search, k=50 (final decoder)
        inversion/results/20261127/summary_final_search_nodup.json  by_n[N].success
    search + retrieval, k=50 (final decoder)
        inversion/results/20261127/summary_final_retr_nodup.json    by_n[N].success
    recovered-cell stage, k=200 / k=50 (before the final search changes)
        inversion/results/20261121/summary_v20261117_reclat_wide_recovered.json
        inversion/results/20261121/summary_k50_recovered.json        by_n[N].success
    nearest training structure in R_ext (k=50)
        inversion/results/20261127/retrieval_baseline_k50.json  sets.strat.by_n[N].sm_match

Output: xtaldist-dev/figures/fig_inversion.{pdf,png,svg}

paper_v6 variant (--v6):
(b) keeps only the final decoder (search, search + retrieval) and the
    nearest-training-structure control; the recovered-cell lines move to SI.
(c) generation in R_ext. Left, per-sampled-vector outcomes in the search
    configuration (no retrieval), for the flow generator (flow_t0.4 and
    flow_t0.4_s1 pooled, 1,320 vectors), the local sampler and the Gaussian
    sampler (660 each):
        inversion/results/20261127/latent_sampling_summary_660.json
            [set]["search"]: decoded, novel_unique_valid,
            novel_unique_valid_ordered, nuv_ordered_ehull_below_0.1
            (pooled flow = "flow_t0.4+flow_t0.4_s1", checked against the sum
            of flow_t0.4 and flow_t0.4_s1 from latent_sampling_summary_660_s1.json)
        inversion/results/20261128/uma_lemat_summary.json
            sets[set]["uma_below_0.1"]; this file exists only for the
            retrieval configuration (its nuv_ordered equals the "retr"
            counts, checked at run time), drawn hatched.
    Median distance ratios as text, from
        inversion/results/20261127/common_dnn_ratio.json sets[set].d_nn_ratio_median
    Right, distribution of the distance to the nearest training vector: a
    placeholder until the per-vector file exists (see TODO in draw_dnn_placeholder).

Usage:
    python inversion/scripts/make_fig_inversion.py
    python inversion/scripts/make_fig_inversion.py --v6 --out fig_inversion_v6
        (writes xtaldist-dev/figures/fig_inversion_v6.{pdf,png,svg})
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

_XT = Path(__file__).resolve().parents[2]  # xtaldist-dev/
RES = _XT / "inversion" / "results"
OUT = _XT / "figures" / "fig_inversion"

BLUE = "#0072B2"
ORANGE = "#E69F00"
PURPLE = "#CC79A7"
GREEN = "#009E73"
VERM = "#D55E00"
SKY = "#56B4E9"
INK = "#222222"
MUTED = "#666666"
GRID = "#DDDDDD"

plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
    "axes.edgecolor": "#888888", "axes.linewidth": 0.8,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.family": "DejaVu Sans",
})

NS = list(range(2, 21))

# R_ext blocks at k = 50 (label, dims, colour)
BLOCKS = [
    ("geometric AMD\n(scale + 50)", 51, BLUE),
    ("chemical AMD\n(50)", 50, VERM),
    ("lattice\n(scale + 50)", 51, GREEN),
    ("composition\n(NMF, 30)", 30, PURPLE),
    ("Gauss.\n(5)", 5, ORANGE),
]
BCOL = {"geo": BLUE, "chem": VERM, "lat": GREEN, "comp": PURPLE, "gauss": ORANGE}


def _load(rel: str) -> dict:
    return json.loads((RES / rel).read_text())


def series() -> list[tuple[str, list[float], dict]]:
    by_n = lambda d: [100 * d["by_n"][str(n)]["success"] for n in NS]
    base = _load("20261127/retrieval_baseline_k50.json")["sets"]["strat"]["by_n"]
    return [
        ("search + retrieval, $k$ = 50",
         by_n(_load("20261127/summary_final_retr_nodup.json")),
         dict(color=ORANGE, marker="s", ls="-", lw=1.5)),
        ("search, $k$ = 50",
         by_n(_load("20261127/summary_final_search_nodup.json")),
         dict(color=BLUE, marker="o", ls="-", lw=1.5)),
        ("search, recovered-cell stage, $k$ = 50",
         by_n(_load("20261121/summary_k50_recovered.json")),
         dict(color=SKY, marker="o", ls="--", lw=1.0, mfc="white")),
        ("search, recovered-cell stage, $k$ = 200",
         by_n(_load("20261121/summary_v20261117_reclat_wide_recovered.json")),
         dict(color=PURPLE, marker="^", ls="--", lw=1.0, mfc="white")),
        ("nearest training structure, $k$ = 50",
         [100 * base[str(n)]["sm_match"] for n in NS],
         dict(color=MUTED, marker="x", ls=":", lw=1.0)),
    ]


# --------------------------------------------------------------------------
# (a) schematic
# --------------------------------------------------------------------------

def _box(ax, x, y, w, h, title, sub, reads, kind, dashed=False):
    fc = "#EEF3F8" if kind == "learned" else "#F4F4F4"
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06",
        fc=fc, ec=MUTED if dashed else INK, lw=0.8,
        ls="--" if dashed else "-"))
    top = y + h
    ax.text(x + w / 2, top - 0.07, title, ha="center", va="top",
            fontsize=7.2, fontweight="bold", color=INK)
    ax.text(x + w / 2, top - 0.24, kind, ha="center", va="top",
            fontsize=5.8, style="italic", color=MUTED)
    ax.text(x + w / 2, top - 0.39, sub, ha="center", va="top",
            fontsize=6.0, color=INK, linespacing=1.15)
    # chips: R_ext blocks (coloured) or other inputs (text) read by the stage
    cx, cy = x + 0.07, y + 0.06
    for key in reads:
        if key in BCOL:
            ax.add_patch(Rectangle((cx, cy), 0.11, 0.09, fc=BCOL[key], ec="none"))
            cx += 0.14
        else:
            t = ax.text(cx, cy + 0.045, key, ha="left", va="center",
                        fontsize=5.6, color=INK)
            cx += CHIP_W[key]


def _arrow(ax, p0, p1, color=INK, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(
        p0, p1, arrowstyle="-|>", mutation_scale=7, lw=0.8, color=color,
        ls=ls, shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))


RX = r"$\mathbf{R}_{\mathrm{ext}}$"
CHIP_W = {RX: 0.26, "cell": 0.26, "train": 0.30}  # advance after text chips (in)


def draw_schematic(ax):
    # axes are sized in inches (see main), so 1 data unit = 1 inch
    ax.set_xlim(0, 7.0)
    ax.set_ylim(0, 2.8)
    ax.set_aspect("equal")
    ax.axis("off")

    # R_ext bar
    total = sum(d for _, d, _ in BLOCKS)
    x0, wbar, ybar, hbar = 0.75, 5.75, 2.30, 0.20
    ax.text(x0 - 0.08, ybar + hbar / 2, RX + " (187)", ha="right",
            va="center", fontsize=7.2, color=INK)
    x = x0
    for i, (lab, d, col) in enumerate(BLOCKS):
        w = wbar * d / total
        ax.add_patch(Rectangle((x, ybar), w, hbar, fc=col, ec="white", lw=0.8))
        if i == len(BLOCKS) - 1:
            ax.text(x + w + 0.05, ybar + hbar / 2, lab.replace("\n", " "),
                    ha="left", va="center", fontsize=5.8, color=col)
        else:
            ax.text(x + w / 2, ybar + hbar + 0.03, lab, ha="center",
                    va="bottom", fontsize=5.8, color=col, linespacing=1.0)
        x += w

    # main pipeline
    W, H, y, gap = 1.18, 1.12, 0.98, 0.12
    xs = [i * (W + gap) for i in range(5)]
    stages = [
        ("$(N,G)$ classifier",
         "top-5 $N$ $\\times$ top-5 $G$\n= 25 $(N,G)$ pairs",
         ["geo", "chem", "comp", "gauss", "cell"], "learned"),
        ("Cell",
         "primitive cell from\nthe lattice block, in\nthe setting of $G$",
         ["lat"], "analytic"),
        ("Wyckoff ranking",
         "enumerated Wyckoff\nassignments ranked;\nbest 25 kept",
         [RX, "cell"], "learned"),
        ("Species transport",
         "species assigned to\nWyckoff sites\n(Sinkhorn)",
         [RX, "cell", "comp"], "learned"),
        ("Coordinate fit",
         "coordinates fitted to\ngeometric AMD, species\nto chemical AMD;\nlowest residual",
         ["geo", "chem"], "optimisation"),
    ]
    for xi, (t, s, r, k) in zip(xs, stages):
        _box(ax, xi, y, W, H, t, s, r, k)
    for a, b in zip(xs[:-1], xs[1:]):
        _arrow(ax, (a + W, y + H / 2), (b, y + H / 2))
    xe = xs[-1] + W
    _arrow(ax, (xe, y + H / 2), (xe + 0.16, y + H / 2))
    ax.text(xe + 0.18, y + H / 2, "crystal", ha="left", va="center",
            fontsize=7.2, fontweight="bold", color=INK)

    # composition (NNLS), feeds the transport head
    cw, ch = 1.35, 0.80
    cx, cy = xs[3] - cw - 0.05, 0.02
    _box(ax, cx, cy, cw, ch, "Composition",
         "NNLS on element\nvectors, rounded to $N$", ["comp"], "analytic")
    _arrow(ax, (cx + cw, cy + ch / 2), (xs[3] + 0.35, y), rad=0.25)

    # optional retrieval initialiser, feeds the coordinate fit
    rw = 1.45
    rx, ry = xs[4] + W / 2 - rw / 2, 0.02
    _box(ax, rx, ry, rw, ch, "Retrieval (optional)",
         "start coordinates from\nnearest training structures",
         ["geo", "train"], "lookup", dashed=True)
    _arrow(ax, (xs[4] + W / 2, ry + ch), (xs[4] + W / 2, y), color=MUTED, ls="--")

    ax.text(0.02, 0.80,
            "chips: inputs of each stage\n"
            "coloured: block of " + RX + "\n"
            "cell: recovered cell parameters\n"
            "train: Alex-MP-20 training split",
            ha="left", va="top", fontsize=5.8, color=MUTED, linespacing=1.35)


# --------------------------------------------------------------------------
# (b) success vs N
# --------------------------------------------------------------------------

def draw_success(ax, v6=False):
    for lab, ys, kw in series():
        if v6 and "recovered-cell" in lab:
            continue
        ax.plot(NS, ys, label=lab, ms=3.6, mew=0.9, **kw)
    ax.set_xlim(1.5, 20.5)
    ax.set_ylim(0, 102)
    ax.set_xticks(NS)
    ax.set_xlabel("atoms per cell $N$")
    ax.set_ylabel("reconstruction success (%)")
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.04),
              handlelength=2.6)


# --------------------------------------------------------------------------
# (c) generation in R_ext (paper_v6)
# --------------------------------------------------------------------------

SAMPLERS = [("flow_t0.4+flow_t0.4_s1", "flow generator", BLUE),
            ("local660", "local sampler", GREEN),
            ("gauss660", "Gaussian sampler", ORANGE)]
OUTCOMES = [("decoded", "decoded"),
            ("novel_unique_valid", "new, unique,\nvalid"),
            ("novel_unique_valid_ordered", "ordered"),
            ("nuv_ordered_ehull_below_0.1", "$\\leq$ 0.1 eV/atom\nMACE hull"),
            ("uma_below_0.1", "$\\leq$ 0.1 eV/atom\nUMA hull")]
COUNT_KEYS = ["samples", "decoded", "novel_unique_valid",
              "novel_unique_valid_ordered", "nuv_ordered_ehull_below_0.1"]


def generation_counts() -> dict:
    lat = _load("20261127/latent_sampling_summary_660.json")
    lat1 = _load("20261127/latent_sampling_summary_660_s1.json")
    uma = _load("20261128/uma_lemat_summary.json")["sets"]
    pool = "flow_t0.4+flow_t0.4_s1"
    for k in COUNT_KEYS:  # pooled flow = sum of the two samples
        if lat[pool]["search"][k] != lat["flow_t0.4"]["search"][k] + lat1["flow_t0.4_s1"]["search"][k]:
            raise ValueError(f"pooled flow {k} differs from the sum of the two samples")
    out = {}
    for key, _, _ in SAMPLERS:
        d = lat[key]["search"]
        if uma[key]["nuv_ordered"] != lat[key]["retr"]["novel_unique_valid_ordered"]:
            raise ValueError(f"{key}: UMA file is not the retrieval configuration")
        out[key] = {k: d[k] for k in COUNT_KEYS}
        out[key]["uma_below_0.1"] = uma[key]["uma_below_0.1"]
    return out


def draw_generation(ax):
    cnt = generation_counts()
    dnn = _load("20261127/common_dnn_ratio.json")["sets"]
    w = 0.26
    for j, (key, lab, col) in enumerate(SAMPLERS):
        n = cnt[key]["samples"]
        for i, (k, _) in enumerate(OUTCOMES):
            v = 100 * cnt[key][k] / n
            uma = k == "uma_below_0.1"
            ax.bar(i + (j - 1) * w, v, w * 0.92, color="white" if uma else col,
                   ec=col, lw=0.8, hatch="//////" if uma else None,
                   label=f"{lab} ({n:,})" if i == 0 else None)
            ax.text(i + (j - 1) * w, v + 1.2, f"{cnt[key][k]}", ha="center",
                    va="bottom", fontsize=5.2, color=INK, rotation=90)
    ax.set_xticks(range(len(OUTCOMES)))
    ax.set_xticklabels([l for _, l in OUTCOMES], fontsize=6.6)
    ax.set_xlim(-0.5, len(OUTCOMES) - 0.5)
    ax.set_ylim(0, 112)
    ax.set_ylabel("sampled vectors (%)")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, loc="upper right", handlelength=1.2,
              title="coordinate search, no retrieval\n(hatched: UMA hull, with retrieval)",
              title_fontsize=6.2, fontsize=6.4)
    med = ", ".join(f"{lab.split()[0]} {dnn[key]['d_nn_ratio_median']:.2f}"
                    for key, lab, _ in SAMPLERS)
    ax.text(0.99, 0.50, "median distance to nearest training\nvector / test median\n" + med,
            transform=ax.transAxes, ha="right", va="top", fontsize=5.8, color=MUTED)
    return cnt


def draw_dnn(ax):
    """Distribution of the per-vector distance ratio d_nn / (test median at
    the same N) for the pooled flow sample, the local and Gaussian samplers,
    and the test-split reference vectors, from
    inversion/results/20261130/dnn_ratio_per_vector.json (written by
    inversion/scripts/dnn_ratio_per_vector_20261201.py; medians checked there
    against inversion/results/20261127/common_dnn_ratio.json)."""
    try:
        dnn = json.loads((RES / "20261130" / "dnn_ratio_per_vector.json").read_text())
    except FileNotFoundError:
        draw_dnn_missing(ax)
        return
    sets = [("flow_t0.4+flow_t0.4_s1", "flow", BLUE),
            ("local660", "local", GREEN),
            ("gauss660", "Gaussian", ORANGE)]
    bins = np.logspace(-1.3, 1.6, 34)
    tr = np.array(dnn["sets"]["test"]["ratio"])
    ax.hist(tr, bins=bins, density=True, color="0.85", ec="none", zorder=1,
            label="test reference")
    for key, lab, col in sets:
        r = np.array(dnn["sets"][key]["ratio"])
        h, edges = np.histogram(r, bins=bins, density=True)
        ax.step(edges[:-1], h, where="post", color=col, lw=1.2, zorder=3,
                label=f"{lab} (med. {dnn['sets'][key]['d_nn_ratio_median']:.2f})")
    ax.set_xscale("log")
    ax.set_xlim(bins[0], bins[-1])
    ax.set_xlabel("distance to nearest training vector\n(units of the test median)",
                  fontsize=7.2)
    ax.set_ylabel("density", fontsize=7.2)
    ax.tick_params(labelsize=6.4)
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=5.8, loc="upper right", handlelength=1.4)
    ax.axvline(1.0, color="0.45", lw=0.8, ls=":", zorder=2)


def draw_dnn_missing(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(VERM); sp.set_linestyle("--"); sp.set_linewidth(1.0)
    ax.text(0.5, 0.5, "dnn_ratio_per_vector.json\nmissing",
            transform=ax.transAxes, ha="center", va="center", fontsize=6.0,
            color=VERM)


def main_v6ab(out: Path):
    fw, fh = 7.0, 6.0
    fig = plt.figure(figsize=(fw, fh))
    axa = fig.add_axes([0.0, 1 - 2.8 / fh, 1.0, 2.8 / fh])
    axb = fig.add_axes([0.075, 0.07, 0.915, 2.55 / fh])
    draw_schematic(axa)
    draw_success(axb, v6=True)
    axa.text(0.0, 2.8, "(a)", fontsize=13, fontweight="bold", va="top")
    axb.text(-0.075, 1.06, "(b)", transform=axb.transAxes, fontsize=13,
             fontweight="bold", va="bottom")
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".pdf", ".png", ".svg"):
        fig.savefig(out.with_suffix(ext))
    plt.close(fig)
    print(f"[plot] wrote {out}.pdf / .png / .svg")


def main_v6(out: Path):
    # SI figure: panels (a)/(b) of the old layout moved to the main text
    # (fig_inversion_v6ab), so only the generation panel remains, with the
    # distance distribution beside it.
    fw, fh = 7.0, 2.75
    fig = plt.figure(figsize=(fw, fh))
    axc1 = fig.add_axes([0.065, 0.17, 0.55, 0.66])
    axc2 = fig.add_axes([0.71, 0.17, 0.27, 0.66])
    cnt = draw_generation(axc1)
    draw_dnn(axc2)
    axc1.text(0.0, 1.06, "generation in " + RX, transform=axc1.transAxes,
              fontsize=8.5, va="bottom")
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in (".pdf", ".png", ".svg"):
        fig.savefig(out.with_suffix(ext))
    plt.close(fig)
    print(json.dumps(cnt, indent=1))
    print(f"[plot] wrote {out}.pdf / .png / .svg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v6", action="store_true",
                    help="paper_v6 layout: reduced (b) and new panel (c)")
    ap.add_argument("--v6ab", action="store_true",
                    help="paper_v6 final: panels (a)+(b) only, v6-reduced (b)")
    ap.add_argument("--out", default="fig_inversion", help="output stem in xtaldist-dev/figures/")
    args = ap.parse_args()
    if args.v6ab:
        return main_v6ab(OUT.with_name(args.out))
    if args.v6:
        return main_v6(OUT.with_name(args.out))
    fw, fh = 7.0, 6.0
    fig = plt.figure(figsize=(fw, fh))
    axa = fig.add_axes([0.0, 1 - 2.8 / fh, 1.0, 2.8 / fh])
    axb = fig.add_axes([0.075, 0.07, 0.915, 2.55 / fh])
    draw_schematic(axa)
    draw_success(axb)
    axa.text(0.0, 2.8, "(a)", fontsize=9, fontweight="bold", va="top")
    axb.text(-0.075, 1.06, "(b)", transform=axb.transAxes, fontsize=9,
             fontweight="bold", va="bottom")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out = OUT.with_name(args.out)
    for ext in (".pdf", ".png", ".svg"):
        fig.savefig(out.with_suffix(ext))
    plt.close(fig)
    print(f"[plot] wrote {out}.pdf / .png / .svg")

if __name__ == "__main__":
    main()

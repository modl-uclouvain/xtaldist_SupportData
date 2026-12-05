#!/usr/bin/env python3
"""
Plots for E8 (chemical-hierarchy statistics at scale). Reads the JSON written by
e8_hierarchy.py and produces the figure that fills the manuscript's E8
placeholder, part (a):

  (a) pass rate vs lambda with bootstrap 95% CIs, stratified by triplet type
  (b) the six-perovskite worked example: the three ordering inequalities
  (c) pairwise (AMD_chem) vs absolute (Gaussian) chemical channel

Parts (b) and (c) of the original placeholder -- the AAMD-vs-GNN-Chamfer scatter
and the static-vs-dynamic isometry leak -- are already reported elsewhere in the
manuscript (Fig. fig:reconstruction and the isometry/alchemical paragraph, both
from the Phase-5 embedding benchmark), so they are not duplicated here.

Paper figure (2026-11-28): python e8_make_plots.py --json figures/e8_hierarchy_mattervial.json
  --worked-example figures/e8_worked_example.json   (the 2026-11-06 rerun used --skip-worked-example; the worked
  example was recomputed with e8_hierarchy.worked_example(CIF_DIR, k=50) and matches the 2026-10-02 run exactly)

Okabe-Ito colourblind-safe palette, consistent with E1/E2/E4/E7.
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

BLUE = "#0072B2"
ORANGE = "#E69F00"
PURPLE = "#CC79A7"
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

TYPE_STYLE = {
    "a_distortion": ("(a) controlled distortion", BLUE, "o"),
    "b_substitution": ("(b) single substitution", ORANGE, "s"),
    "c_double_substitution": ("(c) double vs single", PURPLE, "^"),
}


def _save(fig, stem: Path):
    for ext in (".png", ".svg", ".pdf"):
        fig.savefig(stem.with_suffix(ext))
    plt.close(fig)
    print(f"[plot] wrote {stem}.png / .svg / .pdf")


def _panel_lambda(ax, res):
    lams = [float(x) for x in res["config"]["lambdas"]]
    for ttype, (label, col, mk) in TYPE_STYLE.items():
        tab = res["by_type_and_lambda"].get(ttype, {})
        y, lo, hi = [], [], []
        for lam in lams:
            st = tab.get(str(lam), {})
            y.append(100 * st.get("pass_rate", np.nan))
            lo.append(100 * st.get("ci95_low", np.nan))
            hi.append(100 * st.get("ci95_high", np.nan))
        y = np.array(y); lo = np.array(lo); hi = np.array(hi)
        ax.errorbar(lams, y, yerr=[y - lo, hi - y], color=col, marker=mk,
                    lw=2.3, ms=7, capsize=4, label=label)
    ov = [100 * res["overall_by_lambda"][str(l)]["pass_rate"] for l in lams]
    ax.plot(lams, ov, "--", color=INK, lw=1.8, label="overall", zorder=1)
    ax.axhline(50, color=MUTED, ls=":", lw=1.2)
    ax.text(0.02, 51, "chance", fontsize=9, color=MUTED)
    ax.set_xlabel(r"chemical weight  $\lambda$")
    ax.set_ylabel("pass rate  (%)")
    ax.set_ylim(-4, 108)
    ax.set_xticks(lams)
    ax.set_title("(a)  Ordering pass rate vs $\\lambda$\n(95% CI, bootstrap over families)",
                 fontsize=13)
    ax.legend(frameon=False, fontsize=9.5, loc="lower right",
              bbox_to_anchor=(1.0, 0.06))
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)


def _panel_worked(ax, res):
    we = res.get("worked_example")
    if not we or we.get("error") or "by_fusion_mode" not in we:
        ax.axis("off"); ax.set_title("(b)  worked example unavailable")
        return
    blk = we["by_fusion_mode"].get("LATE_FUSION")
    ineq = blk["inequalities"]
    x = np.arange(len(ineq)); w = 0.36
    lhs = [r["lhs_value"] for r in ineq]
    rhs = [r["rhs_value"] for r in ineq]
    ax.bar(x - w / 2, lhs, w, color=GREEN, label="left side (should be smaller)")
    ax.bar(x + w / 2, rhs, w, color=VERM, label="right side")
    for xi, (l, r) in enumerate(zip(lhs, rhs)):
        ax.text(xi, max(l, r) * 1.04, "PASS" if l < r else "FAIL",
                ha="center", fontsize=11, fontweight="bold",
                color=GREEN if l < r else VERM)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['inequality']}" for r in ineq])
    ax.set_xlabel("ordering inequality")
    ax.set_ylabel("distance  $D_{\\mathrm{late}}$")
    ax.set_ylim(0, max(max(lhs), max(rhs)) * 1.22)
    ax.set_title(f"(b)  Six-perovskite worked example\n"
                 f"{blk['n_passed']}/3 pass (late fusion, $\\lambda$=0.5)",
                 fontsize=13)
    ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)


def _panel_channel(ax, res, lam="0.5"):
    gc = res.get("gaussian_channel")
    if not gc:
        ax.axis("off"); return
    types = list(TYPE_STYLE)
    x = np.arange(len(types)); w = 0.36
    pw, gs = [], []
    for t in types:
        pw.append(100 * res["by_type_and_lambda"][t][lam]["pass_rate"])
        gs.append(100 * gc["by_type_and_lambda"][t][lam]["pass_rate"])
    ax.bar(x - w / 2, pw, w, color=ORANGE,
           label="pairwise  $\\mathrm{AMD}_{\\mathrm{chem}}$")
    ax.bar(x + w / 2, gs, w, color=GREEN, label="absolute  Gaussian block")
    for xi, v in zip(x - w / 2, pw):
        ax.text(xi, v + 1.5, f"{v:.0f}", ha="center", fontsize=10, color=INK)
    for xi, v in zip(x + w / 2, gs):
        ax.text(xi, v + 1.5, f"{v:.0f}", ha="center", fontsize=10, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(["distortion\n(a)", "single sub.\n(b)", "double sub.\n(c)"])
    ax.set_ylabel("pass rate  (%)")
    ax.set_ylim(0, 142)  # headroom for the legend
    ax.set_yticks(range(0, 101, 20))
    ax.set_title(f"(c)  Chemical channel, $\\lambda$={lam}", fontsize=13)
    ax.legend(frameon=False, fontsize=9.5, loc="upper center", ncol=1)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)


def plot_combined(res: dict, out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.4))
    _panel_lambda(axes[0], res)
    _panel_worked(axes[1], res)
    _panel_channel(axes[2], res)
    fig.subplots_adjust(wspace=0.30)
    _save(fig, out)


def plot_pass_table(res: dict, out: Path):
    """Heatmap of pass rate (triplet type x lambda) -- the manuscript's table."""
    lams = [str(x) for x in res["config"]["lambdas"]]
    types = list(TYPE_STYLE)
    M = np.array([[100 * res["by_type_and_lambda"][t][l]["pass_rate"]
                   for l in lams] for t in types])
    fig, ax = plt.subplots(figsize=(9.2, 4.2))
    im = ax.imshow(M, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(lams)))
    ax.set_xticklabels([f"λ={l}" for l in lams])
    ax.set_yticks(range(len(types)))
    ax.set_yticklabels([TYPE_STYLE[t][0] for t in types])
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            st = res["by_type_and_lambda"][types[i]][lams[j]]
            ax.text(j, i, f"{M[i,j]:.1f}%\n[{100*st['ci95_low']:.0f},"
                          f"{100*st['ci95_high']:.0f}]",
                    ha="center", va="center", fontsize=10,
                    color=INK if 20 < M[i, j] < 85 else "white")
    fig.colorbar(im, ax=ax, label="pass rate (%)")
    _save(fig, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path, default=_HERE / "figures" / "e8_hierarchy.json")
    ap.add_argument("--figures-dir", type=Path, default=_HERE / "figures")
    ap.add_argument("--worked-example", type=Path, default=None,
                    help="JSON with the six-perovskite worked example (e8_hierarchy.worked_example output), used "
                         "when --json comes from a run with --skip-worked-example")
    args = ap.parse_args()
    res = json.loads(args.json.read_text())
    if args.worked_example is not None:
        res["worked_example"] = json.loads(args.worked_example.read_text())
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    plot_combined(res, args.figures_dir / "e8_hierarchy_combined")
    plot_pass_table(res, args.figures_dir / "e8_pass_table")


if __name__ == "__main__":
    main()

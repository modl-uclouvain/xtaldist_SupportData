"""Regenerate the N1 figure from the rescored JSON.

Reads data/n1_tnovd_r_mp20<sfx>.json and writes
figures/novelty_n1_tnovd_r_mp20<sfx>.{pdf,png}.  Plots any GNN
reference columns (``tnovd_gnn_*``) added by b1_gnn_tnovd.py when
present.  Grid is 2x4 with the 7 corruption panels filled left-to-
right, top row first; only the trailing empty cell is hidden.

Usage: python plot_n1_figure.py --scale lc
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from ndutils.paths import DATA_DIR, FIG_DIR  # noqa: E402

CORRUPT_NAMES = ["train_leak", "gaussian_noise", "lattice_shear",
                 "supercell", "sub_random", "sub_group", "sub_pettifor"]
TITLES = {"train_leak": "train leak", "gaussian_noise": "Gaussian noise",
          "lattice_shear": "lattice shear", "supercell": "supercell",
          "sub_random": "random subs.", "sub_group": "in-group subs.",
          "sub_pettifor": "Pettifor subs."}
GEN_SETS = [("clean_test", "held-out test"),
            ("xtalmet_cdvae", "cdvae"),
            ("xtalmet_diffcsp", "diffcsp"),
            ("xtalmet_chemeleon", "chemeleon"),
            ("xtalmet_adit", "adit")]
BARS = {"gnn_gold": ("GNN", "#9e9e9e"),
        "rext_gold": ("$R^{\\mathrm{ext}}$", "#48bb78"),
        "eucl_gold": ("$R_{\mathrm{eucl}}$", "#63b3ed"),
        "exact_gold": ("$R$", "#ecc94b")}
STYLE_GOLD = {"eucl_gold": ("o-", "$R_{\mathrm{eucl}}$", "#2b6cb0"),
              "exact_gold": ("s--", "$R$", "#b7791f"),
              "rext_gold": ("P-", "$R^{\\mathrm{ext}}$", "#48bb78"),
              "gnn_gold": ("^-.", "GNN", "#555555")}
STYLE_ALL = {"eucl_d29": ("o-", "$R_{\mathrm{eucl}}$ (d2/9)", "#2b6cb0"),
             "eucl_gold": ("o-", "$R_{\mathrm{eucl}}$ (gold.)", "#63b3ed"),
             "exact_d29": ("s--", "$R$ (d2/9)", "#b7791f"),
             "exact_gold": ("s--", "$R$ (gold.)", "#ecc94b"),
             "rext_d29": ("P-", "$R^{\\mathrm{ext}}$ (d2/9)", "#2f855a"),
             "rext_gold": ("P-", "$R^{\\mathrm{ext}}$ (gold.)", "#48bb78"),
             "gnn_d29": ("^-.", "GNN (d2/9)", "#555555"),
             "gnn_gold": ("^-.", "GNN (gold.)", "#9e9e9e")}


def draw(results, style, outstem, norm=False):
    plt.rcParams.update({"font.size": 15})
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, cname in zip(axes.ravel(), CORRUPT_NAMES):
        c = results["curves"][cname]
        for v, (ls, lab, col) in style.items():
            key = f"tnovd_{v}"
            if key in c:
                ys = np.asarray(c[key], dtype=float)
                if norm:
                    ys = ys / ys[0]
                ax.plot(c["level"], ys, ls, label=lab, ms=3, color=col)
        # In the train-leak panel, overlay the memorisation component
        # (dashed thin lines) to show detection vs. total cancellation.
        if cname == "train_leak" and norm:
            for v, (ls, lab, col) in style.items():
                mkey = f"mem_{v}"
                if mkey in c:
                    ms = np.asarray(c[mkey], dtype=float)
                    ms = ms / ms[0]
                    ax.plot(c["level"], ms, ls, ms=2, color=col,
                            alpha=0.4, lw=1)
        ax.set_title(TITLES[cname])
        ax.set_xlabel("corruption level")
        ax.grid(alpha=0.3)
        # Supercell: all featurisers are exactly invariant; fix the
        # y-range so OT-solver noise does not look like a signal.
        if cname == "supercell" and norm:
            ax.set_ylim(0.9, 1.1)
            ax.axhline(1.0, color="k", lw=0.5, alpha=0.3)
        # Supercell: all featurisers are exactly invariant; fix the
        # y-range so OT-solver noise does not look like a signal.
        if cname == "supercell" and norm:
            ax.set_ylim(0.9, 1.1)
            ax.axhline(1.0, color="k", lw=0.5, alpha=0.3)
    gs = results.get("gen_sets", {})
    ax = axes.ravel()[-1]
    if gs:
        x = np.arange(len(GEN_SETS))
        w = 0.8 / len(BARS)
        for i, (v, (lab, col)) in enumerate(BARS.items()):
            base = gs["clean_test"][v]["total"]
            ys = [gs[s][v]["total"] / base if v in gs.get(s, {})
                  else np.nan for s, _ in GEN_SETS]
            ax.bar(x + i * w, ys, width=w, label=lab, color=col)
        ax.set_xticks(x + w)
        ax.set_xticklabels([lab for _, lab in GEN_SETS],
                           fontsize=12, rotation=30, ha="right")
        ax.set_title("generator sets")
        ax.set_ylabel("TNovD / clean floor", fontsize=12)
        ax.grid(alpha=0.3, axis="y")
    else:
        ax.axis("off")
    ylab = "TNovD / clean floor" if norm else "TNovD"
    axes[0, 0].set_ylabel(ylab)
    axes[1, 0].set_ylabel(ylab)
    axes[0, 0].legend(fontsize=12)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{outstem}.{ext}", dpi=200)
    print("wrote", FIG_DIR / f"{outstem}.pdf")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=["a0", "lc"], default="a0")
    args = ap.parse_args()
    sfx = "" if args.scale == "a0" else "_lc"

    with open(DATA_DIR / f"n1_tnovd_r_mp20{sfx}.json") as fh:
        results = json.load(fh)
    draw(results, STYLE_GOLD, f"novelty_n1_tnovd_r_mp20{sfx}", norm=True)
    draw(results, STYLE_ALL, f"novelty_n1_tnovd_r_mp20{sfx}_calib")


if __name__ == "__main__":
    main()

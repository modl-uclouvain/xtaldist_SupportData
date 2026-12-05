"""Plot N2 (CFTD with R substituted for the GNN identity featuriser).

Reads data/n2_cftd_r_mp20.json and writes
figures/novelty_n2_cftd_r_mp20.{pdf,png}: seven corruption panels plus a
generator-set bar panel, matching the N1 figure layout.

Usage (xtaldist_env):
  python plot_n2_figure.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from ndutils.paths import DATA_DIR, FIG_DIR  # noqa: E402

DATASET = "mp20"

CORRUPT = ["train_leak", "gaussian_noise", "lattice_shear", "supercell",
           "sub_random", "sub_group", "sub_pettifor"]
TITLES = {"train_leak": "train leak", "gaussian_noise": "Gaussian noise",
          "lattice_shear": "lattice shear", "supercell": "supercell",
          "sub_random": "random subs.", "sub_group": "in-group subs.",
          "sub_pettifor": "Pettifor subs."}
GEN_SETS = ["xtalmet_cdvae", "xtalmet_diffcsp", "xtalmet_chemeleon",
            "xtalmet_adit"]
STYLE = {"cftd_gnn": ("o-", "CFTD-GNN", "#2b6cb0"),
         "cftd_r_eucl": ("^--", "$R_{\mathrm{eucl}}$", "#63b3ed"),
         "cftd_r_exact": ("s-.", "$R$", "#b7791f"),
         "cftd_rext": ("P-", "$R^{\\mathrm{ext}}$", "#48bb78")}
STYLE_N = {"cftd_gnn_n": ("o-", "CFTD-GNN", "#2b6cb0"),
           "cftd_r_eucl_n": ("^--", "$R_{\mathrm{eucl}}$", "#63b3ed"),
           "cftd_r_exact_n": ("s-.", "$R$", "#b7791f"),
           "cftd_rext_n": ("P-", "$R^{\\mathrm{ext}}$", "#48bb78")}


def draw(gs, style, outstem, norm=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 15})

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, cname in zip(axes.ravel(), CORRUPT):
        levels = sorted(float(k.rsplit("_", 1)[1]) for k in gs
                        if k.startswith(f"corrupt_{cname}_"))
        for feat, (ls, lab, col) in style.items():
            ys = np.array([gs[f"corrupt_{cname}_{lv:.2f}"].get(feat, {}).get("total", np.nan)
                  for lv in levels], dtype=float)
            if np.isfinite(ys).all():
                if norm:
                    ys = ys / ys[0]
                ax.plot(levels, ys, ls, label=lab, ms=3, color=col)
        # In the train-leak panel, overlay the memorisation component
        # (thin dashed lines) to show detection vs. total cancellation.
        if cname == "train_leak" and norm:
            for feat, (ls, lab, col) in style.items():
                ms = np.array([gs[f"corrupt_train_leak_{lv:.2f}"].get(feat, {}).get("mem", np.nan)
                      for lv in levels], dtype=float)
                if np.isfinite(ms).all():
                    ms = ms / ms[0]
                    ax.plot(levels, ms, ls, ms=2, color=col, alpha=0.4, lw=1)
        ax.set_title(TITLES[cname])
        ax.set_xlabel("corruption level")
        ax.grid(alpha=0.3)
        # Supercell: all featurisers are exactly invariant; fix the
        # y-range so OT-solver noise does not look like a signal.
        if cname == "supercell" and norm:
            ax.set_ylim(0.9, 1.1)
            ax.axhline(1.0, color="k", lw=0.5, alpha=0.3)

    ax = axes.ravel()[-1]
    x = np.arange(len(GEN_SETS))
    w = 0.8 / len(style)
    for i, (feat, (_, lab, col)) in enumerate(style.items()):
        ax.bar(x + i * w,
               [gs[s].get(feat, {}).get("total", np.nan) for s in GEN_SETS],
               width=w, label=lab, color=col)
    ax.set_xticks(x + w)
    ax.set_xticklabels([s.replace("xtalmet_", "") for s in GEN_SETS],
                       fontsize=12, rotation=30, ha="right")
    ax.set_title("generator sets")
    ax.grid(alpha=0.3, axis="y")

    ylab = "CFTD / clean floor" if norm else "CFTD"
    axes[0, 0].set_ylabel(ylab)
    axes[1, 0].set_ylabel(ylab)
    axes[0, 0].legend(fontsize=12)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{outstem}.{ext}", dpi=200)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=["a0", "lc"], default="a0")
    args = ap.parse_args()
    sfx = "" if args.scale == "a0" else "_lc"
    d = json.loads(
        (DATA_DIR / f"n2_cftd_r_{DATASET}{sfx}.json").read_text())
    gs = d["gen_sets"]
    draw(gs, STYLE, f"novelty_n2_cftd_r_{DATASET}{sfx}_raw")
    if "cftd_gnn_n" in gs.get("calib", {}):
        draw(gs, STYLE_N, f"novelty_n2_cftd_r_{DATASET}{sfx}", norm=True)


if __name__ == "__main__":
    main()

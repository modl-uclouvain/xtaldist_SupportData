"""Plot the cSUN-style instance-level novelty battery (N1 addendum).

Reads data/n1_tnovd_r_mp20<sfx>.json (nov_curves / nov_collapse
fields written by b1_gensets_nov.py) and writes
figures/novelty_n1_novsweep_mp20<sfx>.{pdf,png}: seven corruption
panels plus the mode-collapse panel.  Curves are normalised to each
geometry's clean-set value because the geometries are not
commensurable.  Solid lines are novelty N (mean 1-NN distance to the
20k training set); the collapse panel additionally shows uniqueness U
(mean within-set pairwise distance, dotted), which registers collapse
onto novel modes that N cannot see.

Usage (xtaldist_env):
  python plot_n1_novsweep.py --scale lc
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
                 "supercell", "sub_random", "sub_group", "sub_pettifor",
                 "collapse"]
TITLES = {"train_leak": "train leak", "gaussian_noise": "Gaussian noise",
          "lattice_shear": "lattice shear", "supercell": "supercell",
          "sub_random": "random subs.", "sub_group": "in-group subs.",
          "sub_pettifor": "Pettifor subs.", "collapse": "mode collapse"}
LEVELS = [float(f"{x:.2f}") for x in np.arange(0, 1.01, 0.1)]
STYLE = {"nov_gnn": ("^-.", "GNN", "#9e9e9e"),
         "nov_elmam": ("d-", "cSUN $d_{\\mathrm{elm+am}}$", "#4a4a4a"),
         "nov_rext": ("P-", "$R^{\\mathrm{ext}}$", "#48bb78"),
         "nov_eucl": ("o-", "$R_{\mathrm{eucl}}$", "#63b3ed"),
         "nov_exact": ("s--", "$R$", "#ecc94b")}
UNIQ = {"uniq_gnn": ("^:", "GNN (U)", "#9e9e9e"),
        "uniq_elmam": ("d:", "$d_{\\mathrm{elm+am}}$ (U)", "#4a4a4a"),
        "uniq_rext": ("P:", "$R^{\\mathrm{ext}}$ (U)", "#48bb78"),
        "uniq_eucl": ("o:", "$R_{\mathrm{eucl}}$ (U)", "#63b3ed"),
        "uniq_exact": ("s:", "$R$ (U)", "#ecc94b")}


def curve(src, cname, key):
    ys = []
    for lv in LEVELS:
        k = (f"corrupt_{cname}_{lv:.2f}" if cname != "collapse"
             else f"{lv:.2f}")
        ys.append(src.get(k, {}).get(key, np.nan))
    return np.array(ys)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", choices=["a0", "lc"], default="a0")
    args = ap.parse_args()
    sfx = "" if args.scale == "a0" else "_lc"
    with open(DATA_DIR / f"n1_tnovd_r_mp20{sfx}.json") as fh:
        results = json.load(fh)

    plt.rcParams.update({"font.size": 15})
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, cname in zip(axes.ravel(), CORRUPT_NAMES):
        src = (results["nov_collapse"] if cname == "collapse"
               else results["nov_curves"])
        ymax = 0.0
        for v, (ls, lab, col) in STYLE.items():
            ys = curve(src, cname, v)
            if np.isfinite(ys).all():
                r = ys / ys[0]
                ax.plot(LEVELS, r, ls, label=lab, ms=3, color=col)
                ymax = max(ymax, np.nanmax(np.abs(r - 1)))
        if cname == "collapse":
            for v, (ls, lab, col) in UNIQ.items():
                ys = curve(src, cname, v)
                if np.isfinite(ys).all():
                    ax.plot(LEVELS, ys / ys[0], ls, ms=3, color=col,
                            alpha=0.65)
        ax.set_title(TITLES[cname])
        if ymax < 0.02:
            ax.set_ylim(0.98, 1.02)
        if cname == "collapse":
            ax.plot([], [], color="k", ls="-", lw=1, label="N")
            ax.plot([], [], color="k", ls=":", lw=1, label="U")
            ax.legend(fontsize=11, loc="lower left")
        ax.set_xlabel("corruption level")
        ax.grid(alpha=0.3)
    axes[0, 0].set_ylabel("novelty / clean")
    axes[1, 0].set_ylabel("novelty / clean")
    axes[0, 0].legend(fontsize=12)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"novelty_n1_novsweep_mp20{sfx}.{ext}",
                    dpi=200)
    print("wrote", FIG_DIR / f"novelty_n1_novsweep_mp20{sfx}.pdf")


if __name__ == "__main__":
    main()

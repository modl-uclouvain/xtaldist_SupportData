"""Replot the polymorph-stability figure as a 2x2 stack for readability
(paper_v6 iteration 5, 2026-12-07).  Reads the saved results of
b5_polymorph_stability.py (benchmarks/novelty_distance/data/
n5_polymorph_stability_lc.json); recomputes nothing.  Same panels, same
correlations, same data — layout only.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA = Path(__file__).resolve().parent / "data" / "n5_polymorph_stability_lc.json"
FIG_DIR = Path(__file__).resolve().parents[2] / "figures"

d = json.loads(DATA.read_text())
pairs = d["pairs"]
corr = d["correlations"]

panels = [m for m in ("d_r", "d_chamfer", "d_mv_pool", "d_mace") if m in pairs]
labels = {"d_r": r"$d_R$", "d_chamfer": "Chamfer (GNN)",
          "d_mv_pool": "pooled MatterVial", "d_mace": "MACE-MP-0b3"}

dE = np.array(pairs["dE"], dtype=float)
fig, axes = plt.subplots(2, 2, figsize=(7.6, 6.6), sharex=False, sharey=True)
for ax, m in zip(axes.flat, panels):
    x = np.array(pairs[m], dtype=float)
    mask = np.isfinite(dE) & np.isfinite(x)
    ax.scatter(x[mask], dE[mask], s=4, alpha=0.25, c="0.35")
    c = corr[m]
    ax.set_xlabel(labels[m])
    ax.set_title(f"$r={c['pearson_r']:.3f}$  $(\\rho={c['spearman_rho']:.3f})$",
                 fontsize=11)
axes[0, 0].set_ylabel(r"$|\Delta E_{\mathrm{hull}}|$ (eV/atom)")
axes[1, 0].set_ylabel(r"$|\Delta E_{\mathrm{hull}}|$ (eV/atom)")
fig.suptitle("Polymorph energy differences vs. distance metrics (T5.3 pairs)")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(FIG_DIR / f"novelty_n5_stability_lc.{ext}", dpi=200)
print("wrote", FIG_DIR / "novelty_n5_stability_lc.pdf")

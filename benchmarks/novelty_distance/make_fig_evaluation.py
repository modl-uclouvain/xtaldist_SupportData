#!/usr/bin/env python3
"""Figure fig:evaluation (paper_v5, Per-structure evaluation of generated crystals).

  (a) copy-detection ROC on the structures with a same-formula training structure:
      R (distance to the nearest same-formula training structure, default formulation),
      TNovD per-structure memorisation term (quantile calibration, tnovd_gnn_gold) and CFTD
      per-structure memorisation term (cftd_gnn_n). TNovD / CFTD are scored on copies whose
      source lies in their reference subsets (in20 / in10), exactly as in b21_copy_exhaustive.py.
      Inputs: data/n21_copy_exhaustive_scores.parquet (labels + scores), AUCs cross-checked
      against data/n21_copy_exhaustive.json.
  (b) ADiT copies (n21 StructureMatcher labels): R to the nearest same-formula training structure
      before and after MACE-MP-0b3 relaxation, stacked by the R block that sets the L-inf distance.
      Raw f_R vectors: data/n13_full/A/gen_adit_*.json (f_r); relaxed f_R vectors (F0 = default R):
      data/n20_relax_forms/F0/relaxed_gen_adit.npz; training vectors: n13_pilot_cache/main/f_train.npy.
      The raw distances reproduce the n21 R column exactly (checked at run time).
  (c) two-axis map for MP-20 test, MatterGen, ADiT, CDVAE: relaxation distance R(raw, relaxed)
      (data/n13_full_relaxall.json, relax[].r_before_after) against novelty after relaxation
      (data/n13_relaxed_nn_relaxall.json, after_nn), t = 0.03; group fractions cross-checked
      against data/n14_summary.json two_axis.
  (d) (paper_v6, only with --with-two-axis-panel) stacked bars of the four groups of the two-axis
      profile (t = 0.03, reference R, MACE-MP-0b3 relaxation) for MP-20 test and the six generators,
      read from data/n14_summary.json two_axis[set]["0.03"][group].frac, the file registered for the
      two-axis claims in reproducibility/claims.toml (table tab:two_axis).

Numbers computed here are written to data/<out stem>_numbers.json (default data/fig_evaluation_numbers.json).
Run (xtaldist_env, login node is fine):  python make_fig_evaluation.py
Output: xtaldist-dev/figures/fig_evaluation.{pdf,png,svg}
paper_v6 figure (adds panel (d)):
  python make_fig_evaluation.py --with-two-axis-panel --out fig_evaluation_v6
Output: xtaldist-dev/figures/fig_evaluation_v6.{pdf,png,svg}, data/fig_evaluation_v6_numbers.json
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from b13_identity import F_TRAIN  # noqa: E402
from b13_pilot import BLOCKS  # noqa: E402
from b21_copy_exhaustive import train_formulas  # noqa: E402
from ndutils.paths import DATA_DIR, FIG_DIR  # noqa: E402

BLUE, ORANGE, PURPLE, GREEN, VERM, YELLOW = "#0072B2", "#E69F00", "#CC79A7", "#009E73", "#D55E00", "#B7950B"
INK, MUTED, GRID = "#222222", "#666666", "#DDDDDD"

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 10.5, "axes.labelsize": 10,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
    "axes.edgecolor": "#888888", "axes.linewidth": 0.8,
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.family": "DejaVu Sans",
})

BLOCK_STYLE = [  # (block key in b13_pilot.BLOCKS, label, colour)
    ("crystal_shape", "crys. shape", BLUE),
    ("lattice_shape", "lat. shape", GREEN),
    ("scale", "crys. scale", PURPLE),
    ("lattice_scale", "lat. scale", YELLOW),
    ("gaussian", "Gaussian", VERM),
]
MAP_SETS = [("test", "MP-20 test"), ("gen_mattergen", "MatterGen"), ("gen_adit", "ADiT"), ("gen_cdvae", "CDVAE")]
T = 0.03
FLOOR = 1e-4


def panel_a(ax, num):
    d = pd.read_parquet(DATA_DIR / "n21_copy_exhaustive_scores.parquet")
    ref = json.load(open(DATA_DIR / "n21_copy_exhaustive.json"))["detectors"]
    y, h = d["copy"].to_numpy(), d["has_formula"].to_numpy()
    series = [  # (label, score, mask, colour, json key)
        ("$R$, same formula", -np.minimum(d["R"].to_numpy(), 1e6), h, BLUE, "R"),
        ("TNovD", d["tnovd_gnn_gold"].to_numpy(), h & (~y | d["in20"].to_numpy()), ORANGE,
         "tnovd_gnn_gold"),
        ("CFTD", d["cftd_gnn_n"].to_numpy(), h & (~y | d["in10"].to_numpy()), PURPLE, "cftd_gnn_n"),
    ]
    num["a"] = {}
    for lab, s, m, c, key in series:
        auc = roc_auc_score(y[m], s[m])
        if not np.isclose(auc, ref[key]["auc_filtered"], atol=1e-9):
            raise ValueError(f"{key}: AUC {auc} differs from n21_copy_exhaustive.json")
        fpr, tpr, _ = roc_curve(y[m], s[m])
        ax.plot(fpr, tpr, color=c, lw=1.5, label=f"{lab} ({auc:.2f})")
        num["a"][key] = {"auc": auc, "n": int(m.sum()), "n_copies": int(y[m].sum())}
    # operating points of R quoted in the text
    yh, rh = y[h], d["R"].to_numpy()[h]
    for t, txy in ((0.06, (0.36, 0.70)), (0.04, (0.36, 0.61))):
        p = rh < t
        fp, tp = p[~yh].mean(), p[yh].mean()
        ax.plot(fp, tp, "o", ms=3.5, color=BLUE, mec="white", mew=0.6, zorder=3)
        ax.annotate(f"$R<{t}$", (fp, tp), xytext=txy, fontsize=6.5, color=INK, va="center",
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=1, shrinkB=2))
        num["a"][f"R_t{t}_filtered"] = {"fpr": float(fp), "tpr": float(tp)}
    ax.plot([0, 1], [0, 1], ls=":", color=MUTED, lw=0.8)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.set_aspect("equal")
    ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate")
    ax.set_title("(a) copy detection", loc="left")
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.06), title="score (ROC AUC)", title_fontsize=6.5, fontsize=6.5, markerfirst=False, handlelength=1.1, borderaxespad=0.1, labelspacing=0.2)
    ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)


def nearest_same_formula(f, cand, Ft, okt):
    c = [j for j in cand if okt[j]]
    D = np.abs(Ft[c] - f)
    m = D.max(1)
    k = int(m.argmin())
    return float(m[k]), BLOCKS[int(D[k].argmax())]


def panel_b(ax_top, ax_bot, num):
    s = "gen_adit"
    _, by = train_formulas()
    Ft = np.load(F_TRAIN); okt = np.isfinite(Ft).all(1)
    Fq = np.asarray(sum((json.load(open(f))["f_r"] for f in
                         sorted(glob.glob(str(DATA_DIR / "n13_full" / "A" / f"{s}_[0-9][0-9][0-9][0-9][0-9].json")))), []),
                    float)
    z = np.load(DATA_DIR / "n20_relax_forms" / "F0" / f"relaxed_{s}.npz")
    Fr = np.full_like(Fq, np.nan); Fr[z["index"]] = z["rows"]
    S = pickle.load(open(DATA_DIR / "n13_full" / "sets" / f"{s}.pkl", "rb"))["structures"]
    sc = pd.read_parquet(DATA_DIR / "n21_copy_exhaustive_scores.parquet")
    a = sc[sc["set"] == s].reset_index(drop=True)  # rows follow the set index (n21 labels.pkl order)
    rows = []
    for i in np.flatnonzero(a["copy"].to_numpy()):
        cand = by[S[i].composition.reduced_formula]
        rows.append((*nearest_same_formula(Fq[i], cand, Ft, okt), *nearest_same_formula(Fr[i], cand, Ft, okt)))
    rb, bb, ra, ba = (np.array(v) for v in zip(*rows))
    rb, ra = rb.astype(float), ra.astype(float)
    if not np.allclose(rb, a["R"].to_numpy()[a["copy"].to_numpy()]):
        raise ValueError("raw same-formula R does not reproduce n21 R")
    bins = np.logspace(-3, 0, 46)
    num["b"] = {"n_copies": int(len(rb))}
    for ax, r, b, name, key in ((ax_top, rb, bb, "as generated", "before"),
                                (ax_bot, ra, ba, "after relaxation", "after")):
        rc = np.clip(r, bins[0], bins[-1])
        ax.hist([rc[b == k] for k, _, _ in BLOCK_STYLE], bins=bins, stacked=True,
                color=[c for _, _, c in BLOCK_STYLE], label=[l for _, l, _ in BLOCK_STYLE],
                edgecolor="white", linewidth=0.3)
        med = float(np.median(r))
        ax.axvline(med, color=INK, ls="--", lw=0.8)
        ax.text(med * 1.1, 0.78, f"median {med:.3f}", transform=ax.get_xaxis_transform(),
                fontsize=6.5, color=INK, va="top", ha="left")
        frac = collections.Counter(b)
        ax.text(0.985, 0.93, name, transform=ax.transAxes, fontsize=7.5, va="top", ha="right", color=INK)
        ax.set_xscale("log"); ax.set_xlim(bins[0], bins[-1])
        ax.set_ylim(0, ax.get_ylim()[1] * 1.25)
        ax.set_ylabel("copies")
        ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
        num["b"][key] = {"median": med, "frac_below_0.01": float((r < 0.01).mean()),
                         "frac_below_0.001": float((r < 1e-3).mean()),
                         "block_frac": {k: frac[k] / len(b) for k, _, _ in BLOCK_STYLE}}
    num["b"]["frac_after_below_before"] = float((ra < rb).mean())
    ax_top.tick_params(labelbottom=False)
    ax_bot.set_xlabel("$R$ to nearest same-formula training structure")
    ax_top.set_title("(b) ADiT copies", loc="left")
    ax_top.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.02, 0.98), ncol=1, handlelength=0.9, handletextpad=0.5, markerfirst=False, title="block", fontsize=6, title_fontsize=6.5, labelspacing=0.15, borderaxespad=0.1)


def panel_c(axes, num):
    full = json.load(open(DATA_DIR / "n13_full_relaxall.json"))["sets"]
    rnn = json.load(open(DATA_DIR / "n13_relaxed_nn_relaxall.json"))
    summ = json.load(open(DATA_DIR / "n14_summary.json"))["two_axis"]
    groups = [("near_relaxed", (0.03, 0.04), "left", "bottom"), ("near_unrelaxed", (0.97, 0.04), "right", "bottom"),
              ("novel_relaxed", (0.03, 0.97), "left", "top"), ("novel_unrelaxed", (0.97, 0.97), "right", "top")]
    num["c"] = {}
    for ax, (s, name) in zip(axes, MAP_SETS):
        rel = {o["i"]: o for o in full[s]["relax"]}
        nn = {r["i"]: r for r in rnn[s]}
        idx = sorted(i for i in rel if "steps" in rel[i] and i in nn)  # as b14_summary.py
        x = np.array([rel[i]["r_before_after"] for i in idx])
        y = np.array([nn[i]["after_nn"] for i in idx])
        g = {"near_relaxed": (x <= T) & (y <= T), "near_unrelaxed": (x > T) & (y <= T),
             "novel_relaxed": (x <= T) & (y > T), "novel_unrelaxed": (x > T) & (y > T)}
        fr = {k: float(m.mean()) for k, m in g.items()}
        for k in fr:
            if not np.isclose(fr[k], summ[s][str(T)][k]["frac"]):
                raise ValueError(f"{s} {k}: fraction differs from n14_summary.json")
        num["c"][s] = {"n": len(idx), "frac": fr, "frac_x_below_floor": float((x < FLOOR).mean())}
        ax.scatter(np.clip(x, FLOOR, 1), np.clip(y, FLOOR, 1), s=1.2, lw=0, color=BLUE, alpha=0.25,
                   rasterized=True)
        ax.axvline(T, color=INK, lw=0.7, ls="--"); ax.axhline(T, color=INK, lw=0.7, ls="--")
        for k, (px, py), ha, va in groups:
            py2 = 0.02 if py < 0.5 else py
            ax.text(px, py2, f"{100 * fr[k]:.0f}%", transform=ax.transAxes, ha=ha, va=va, fontsize=7,
                    color=INK, zorder=6,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(FLOOR * 0.7, 1); ax.set_ylim(FLOOR * 0.7, 1)
        ax.set_xticks([1e-4, 1e-3, 1e-2, 1e-1]); ax.set_xticklabels(["$10^{-4}$", "", "$10^{-2}$", ""])
        ax.set_title(name, fontsize=9.5)
        ax.set_xlabel("relaxation distance")
        ax.grid(color=GRID, lw=0.5); ax.set_axisbelow(True)
    axes[0].set_ylabel("novelty after relaxation")
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    # group names, once, on the first map
    a0 = axes[0]
    for txt, (px, py) in (("near,\nrelaxed", (0.03, 0.22)), ("near,\nunrelaxed", (0.97, 0.22)),
                          ("novel,\nrelaxed", (0.03, 0.78)), ("novel,\nunrelaxed", (0.97, 0.78))):
        a0.text(px, py, txt, transform=a0.transAxes, ha="left" if px < 0.5 else "right",
                va="center", fontsize=6, color=MUTED, zorder=4,
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))


TWO_AXIS_SETS = [("test", "MP-20 test"), ("gen_mattergen", "MatterGen"), ("gen_chemeleon", "Chemeleon"),
                 ("gen_diffcsp", "DiffCSP"), ("gen_diffcsppp", "DiffCSP++"), ("gen_adit", "ADiT"),
                 ("gen_cdvae", "CDVAE")]
TWO_AXIS_GROUPS = [("near_relaxed", "near, relaxed", BLUE), ("near_unrelaxed", "near, unrelaxed", "#56B4E9"),
                   ("novel_relaxed", "novel, relaxed", GREEN), ("novel_unrelaxed", "novel, unrelaxed", ORANGE)]


def panel_d(ax, num):
    summ = json.load(open(DATA_DIR / "n14_summary.json"))["two_axis"]
    num["d"] = {}
    ys = np.arange(len(TWO_AXIS_SETS))[::-1]
    for y, (s, name) in zip(ys, TWO_AXIS_SETS):
        fr = [summ[s][str(T)][k]["frac"] for k, _, _ in TWO_AXIS_GROUPS]
        if not np.isclose(sum(fr), 1.0, atol=2e-3):
            raise ValueError(f"{s}: two-axis fractions sum to {sum(fr)}")
        num["d"][s] = dict(zip([k for k, _, _ in TWO_AXIS_GROUPS], fr))
        left = 0.0
        for f, (k, lab, c) in zip(fr, TWO_AXIS_GROUPS):
            ax.barh(y, 100 * f, left=100 * left, height=0.66, color=c, edgecolor="white", linewidth=0.8,
                    label=lab if s == "test" else None)
            if f >= 0.06:
                ax.text(100 * (left + f / 2), y, f"{100 * f:.0f}", ha="center", va="center", fontsize=6.5,
                        color="white" if c in (BLUE, GREEN) else INK)
            left += f
    ax.set_yticks(ys); ax.set_yticklabels([n for _, n in TWO_AXIS_SETS])
    ax.set_xlim(0, 100); ax.set_ylim(ys[-1] - 0.5, ys[0] + 0.5)
    ax.set_xlabel("structures (%)")
    ax.set_title(f"(d) two-axis profile ($t={T}$, MACE-MP-0b3 relaxation)", loc="left")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=4, handlelength=1.0, markerfirst=False)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-two-axis-panel", action="store_true",
                    help="add panel (d), stacked two-axis groups for MP-20 test and six generators (paper_v6)")
    ap.add_argument("--out", default="fig_evaluation", help="output stem in xtaldist-dev/figures/")
    args = ap.parse_args()
    num = {}
    if args.with_two_axis_panel:
        fig = plt.figure(figsize=(7.0, 8.3))
        outer = fig.add_gridspec(3, 1, height_ratios=[1.25, 1.0, 0.95], hspace=0.58)
    else:
        fig = plt.figure(figsize=(7.0, 5.4))
        outer = fig.add_gridspec(2, 1, height_ratios=[1.25, 1.0], hspace=0.58)
    top = outer[0].subgridspec(1, 2, width_ratios=[1.0, 1.25], wspace=0.34)
    ax_a = fig.add_subplot(top[0])
    bgs = top[1].subgridspec(2, 1, hspace=0.12)
    ax_b1 = fig.add_subplot(bgs[0]); ax_b2 = fig.add_subplot(bgs[1], sharex=ax_b1)
    cgs = outer[1].subgridspec(1, 4, wspace=0.12)
    ax_c = [fig.add_subplot(cgs[k]) for k in range(4)]
    panel_a(ax_a, num)
    panel_b(ax_b1, ax_b2, num)
    panel_c(ax_c, num)
    ax_c[0].text(0.0, 1.13, f"(c) relaxation distance and novelty after relaxation ($t={T}$)",
                 transform=ax_c[0].transAxes, fontsize=8.5, ha="left")
    if args.with_two_axis_panel:
        dgs = outer[2].subgridspec(1, 2, width_ratios=[0.12, 1.0])
        panel_d(fig.add_subplot(dgs[1]), num)
    stem = FIG_DIR / args.out
    for ext in (".png", ".svg", ".pdf"):
        fig.savefig(stem.with_suffix(ext))
    plt.close(fig)
    (DATA_DIR / f"{args.out}_numbers.json").write_text(json.dumps(num, indent=1))
    print(json.dumps(num, indent=1))
    print(f"wrote {stem}.png / .svg / .pdf")


if __name__ == "__main__":
    main()

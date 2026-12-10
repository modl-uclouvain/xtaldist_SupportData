"""Linearity profiles: deviation delta(x) from the interpolation line along the path, per representation and path
family (draft main-text figure, 2026-12-08).

Same paths and filters as the registered statistic (benchmarks/linearity/summarise_by_file.py, claims.toml,
make_fig_linearity_comparison.py): strain paths in uniaxial mode, substitution paths of single_element scope; the
value at x = 0.5 is the registered median.

  summarise   raw per-path CSVs (xtaldist_experiments/E_linearity, 1.7 GiB, not in git) ->
              benchmarks/linearity/results/linearity_profiles_v7.csv (median and quartiles of delta per family,
              representation and x; n paths)
  plot        that CSV -> figures/fig_linearity_profiles_v7.{pdf,png}

Usage: python make_fig_linearity_profiles.py summarise --src <xtaldist_experiments/E_linearity>
       python make_fig_linearity_profiles.py plot
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CSV = HERE / "results" / "linearity_profiles_v7.csv"  # v7: Coulomb eigenvalue spectrum in place of the sorted matrix
OUT = HERE.parents[1] / "figures" / "fig_linearity_profiles_v7"
FAMILIES = [("strain", "task_e9_strain/results/e9_strain"),
            ("displacement", "task_e10_displacement/results/e10_displacement"),
            ("substitution", "task_e11ext_chemistry/results/e11ext_chemistry")]
REPS = [  # file suffix, label, colour, line width
    ("early_fusion_pca15", "$R$", "#D55E00", 2.2),
    ("orb", "MLIP features (ORB)", "#0072B2", 1.3),
    ("soap", "SOAP", "#009E73", 1.3),
    ("matrix_fingerprint_pca15", "matrix fingerprint", "#CC79A7", 1.3),
    ("coulomb_matrix", "Coulomb spectrum", "0.6", 1.0),  # eigenvalue spectrum (2026-12-08; was the row-sorted matrix)
]


def summarise(src):
    rows = []
    for fam, stem in FAMILIES:
        for suf, *_ in REPS:
            df = pd.read_csv(src / f"{stem}_results_{suf}.csv")
            col = "delta_total" if "delta_total" in df.columns else [c for c in df.columns if c.startswith("delta")][0]
            if "scope" in df.columns:
                df = df[df["scope"] == "single_element"]
            if "mode" in df.columns and fam == "strain":
                df = df[df["mode"] == "uniaxial"]
            for x, g in df.groupby(df["x"].round(3)):
                v = g[col].to_numpy(float)
                rows.append({"family": fam, "rep": suf, "x": x, "n_paths": len(v), "median": np.median(v),
                             "q25": np.quantile(v, 0.25), "q75": np.quantile(v, 0.75)})
    CSV.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(CSV, index=False)
    print("wrote", CSV)


def plot():
    """Strain and displacement panels: deviation axis broken at LOW, with a short linear lower part (one third of the
    height) that resolves R and the representations close to it; substitution panel: a single linear axis."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})
    LOW, HIGH = 0.06, 0.45
    d = pd.read_csv(CSV)
    fig = plt.figure(figsize=(7.0, 2.35))
    gs = fig.add_gridspec(2, 3, height_ratios=[2, 1], hspace=0.06, wspace=0.24)

    def draw(ax, fam):
        for suf, lab, c, lw in REPS:
            g = d[(d.family == fam) & (d.rep == suf)].sort_values("x")
            ax.plot(g.x, g["median"], color=c, lw=lw, label=lab, ls="--" if suf.startswith("coulomb") else "-",
                    zorder=5 if suf == REPS[0][0] else 3)
        ax.axvline(0.5, color="0.85", lw=0.6, zorder=0)
        ax.set_xlim(0, 1)

    handles = None
    for col, (fam, _) in enumerate(FAMILIES):
        n = int(d[(d.family == fam) & (d.rep == REPS[0][0])]["n_paths"].max())
        if fam == "substitution":
            ax = fig.add_subplot(gs[:, col]); draw(ax, fam)
            ax.set_ylim(0, HIGH); ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
            ax.set_title(f"{fam} ({n:,} paths)", fontsize=9)
            ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"]); ax.set_xlabel("$x$ along the path")
            continue
        top = fig.add_subplot(gs[0, col]); bot = fig.add_subplot(gs[1, col], sharex=top)
        draw(top, fam); draw(bot, fam)
        top.set_ylim(LOW, HIGH); bot.set_ylim(0, LOW)
        top.spines["bottom"].set_visible(False); top.tick_params(axis="x", bottom=False, labelbottom=False)
        top.set_yticks([0.1, 0.2, 0.3, 0.4]); bot.set_yticks([0, 0.05])
        kw = dict(color="0.3", clip_on=False, lw=0.8)  # break marks on the left axis
        top.plot([-0.025, 0.025], [LOW - 0.006, LOW + 0.006], transform=top.get_yaxis_transform(), **kw)
        bot.plot([-0.025, 0.025], [LOW - 0.006, LOW + 0.006], transform=bot.get_yaxis_transform(), **kw)
        bot.set_xticks([0, 0.5, 1], ["0", "0.5", "1"]); bot.set_xlabel("$x$ along the path")
        top.set_title(f"{fam} ({n:,} paths)", fontsize=9)
        if col == 0:
            handles = bot.get_legend_handles_labels()
        else:  # same scale as the strain panel
            top.tick_params(labelleft=False); bot.tick_params(labelleft=False)
    fig.supylabel(r"deviation $\delta(x)$", x=0.04, fontsize=9.5)
    fig.legend(*handles, frameon=False, fontsize=9, loc="lower center", ncol=len(REPS), bbox_to_anchor=(0.5, -0.22),
               columnspacing=1.2, handlelength=1.6)
    for ext in ("pdf", "png"):
        fig.savefig(OUT.with_suffix("." + ext), dpi=300, bbox_inches="tight")
    print("wrote", OUT)
    mid = d[np.isclose(d.x, 0.5)].pivot(index="rep", columns="family", values="median")
    print(mid.round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["summarise", "plot"])
    ap.add_argument("--src", type=Path)
    a = ap.parse_args()
    summarise(a.src) if a.stage == "summarise" else plot()

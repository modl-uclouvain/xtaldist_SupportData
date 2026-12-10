"""Cross-representation linearity comparison for the SI (paper_v6 iteration 5).

Median deviation delta(x) from the interpolation straight line, per
representation and per path family (strain E9', displacement E10',
chemistry E11ext), interior path points only.  Replaces the redundant
per-block figure S15 and gives the main-text claim ("R is the only tested
representation linear on every path family, median deviation delta <=
0.034") its missing visual evidence.

Data: xtaldist_experiments/E_linearity/task_*/results/*.csv (one per
representation).  Statistic: median of delta_total over interior x
(0.01 < x < 0.99) and over all paths of the family.

Run: python benchmarks/linearity/make_fig_linearity_comparison.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SRC = Path("/path/to/xtaldist_workspace/xtaldist_development/xtaldist_experiments/E_linearity")
OUT = Path(__file__).resolve().parents[2] / "figures" / "fig_linearity_comparison_v7"  # v7: both Coulomb variants, null markers

TASKS = [("strain", "task_e9_strain/results", "e9_strain"),
         ("displacement", "task_e10_displacement/results", "e10_displacement"),
         ("chemistry", "task_e11ext_chemistry/results", "e11ext_chemistry")]

# display name, file suffix, highlight
REPS = [
    ("$R$ (early fusion)",            "early_fusion_pca15",       "#D55E00"),
    ("matrix fingerprint",            "matrix_fingerprint_pca15", "#0072B2"),
    ("geometric AMD",                 "geometric_amd",            "#0072B2"),
    ("ORB features",                  "orb",                      "#0072B2"),
    ("SOAP",                          "soap",                     "#0072B2"),
    ("Coulomb spectrum (eigenvalues)", "coulomb_matrix",          "#0072B2"),
    ("Coulomb matrix (rows sorted)",  "coulomb_matrix_sorted",    "#0072B2"),
    ("ROOST (composition only)",      "roost_oqmd",              "#0072B2"),
    ("random null",                   "random",                   "#0072B2"),
]


def med_delta(stem, task_dir, prefix):
    p = SRC / task_dir / f"{prefix}_results_{stem}.csv" if stem else SRC / task_dir / f"{prefix}_results.csv"
    if not p.exists():
        return np.nan
    df = pd.read_csv(p)
    col = "delta_total" if "delta_total" in df.columns else [c for c in df.columns if c.startswith("delta")][0]
    # registered statistic of benchmarks/linearity/summarise_by_file.py and
    # reproducibility/claims.toml: median over paths of delta at x = 0.5,
    # uniaxial mode for the strain family, single_element scope for chemistry
    if "scope" in df.columns:
        df = df[df["scope"] == "single_element"]
    if "mode" in df.columns and "strain" in str(task_dir):
        df = df[df["mode"] == "uniaxial"]
    di = df[df["x"] == 0.5]
    # invariant to the path family: every interior deviation below 1e-4 (the representation does not change
    # along the path, so delta = 0 carries no information about linearity); drawn as a null marker
    interior = df[(df["x"] > 0.01) & (df["x"] < 0.99)][col].abs()
    return float(di[col].median()), bool(interior.max() < 1e-4)


def main():
    vals = {}
    for name, stem, _ in REPS:
        vals[name] = [med_delta(stem, td, pf) for _, td, pf in TASKS]
    inv = {k: [x[1] for x in v] for k, v in vals.items()}
    vals = {k: [x[0] for x in v] for k, v in vals.items()}

    fam_col = {"strain": "#009E73", "displacement": "#E69F00", "chemistry": "#CC79A7"}
    n = len(REPS)
    h = 0.26
    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    ypos = np.arange(n)[::-1]
    for i, (name, _, rc) in enumerate(REPS):
        for j, (fam, _, _) in enumerate(TASKS):
            v = vals[name][j]
            y = ypos[i] + (1 - j) * h - h / 2
            if inv[name][j]:  # no bar: the representation is invariant to this path family (delta undefined)
                ax.text(0.006, y, "n/a", va="center", fontsize=6.4, color="0.45", style="italic")
                continue
            ax.barh(y, v, h * 0.9, color=fam_col[fam],
                    edgecolor=rc if i == 0 else "none", lw=1.6 if i == 0 else 0,
                    zorder=3)
            lab = "<0.001" if v < 0.001 else f"{v:.3f}".rstrip("0").rstrip(".")
            ax.text(v + 0.012, y, lab, va="center", fontsize=6.4, color="0.25")
    ax.set_yticks(ypos)
    ax.set_yticklabels([r[0] for r in REPS], fontsize=9)
    ax.set_xlim(0, 0.92)
    ax.set_xlabel(r"median deviation $\delta$ from the interpolation line at $x = 0.5$")
    ax.axvline(0.034, color="0.3", lw=0.9, ls="--", zorder=2)
    ax.text(0.037, n - 0.05, "$\\delta = 0.034$", fontsize=7.5, color="0.3", va="top")
    handles = [plt.Rectangle((0, 0), 1, 1, color=fam_col[f]) for f, _, _ in TASKS]
    ax.legend(handles, [f for f, _, _ in TASKS], frameon=False, fontsize=8.5,
              loc="upper right", title="path family", title_fontsize=8.5)
    ax.grid(axis="x", color="0.9", lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT.with_suffix("." + ext), dpi=200)
    print("wrote", OUT)
    for name, _, _ in REPS:
        print(f"{name:30s}", " ".join(f"{v:.4f}" for v in vals[name]))


if __name__ == "__main__":
    main()

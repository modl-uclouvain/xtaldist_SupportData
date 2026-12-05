#!/usr/bin/env python3
"""
E1 - Task 4: Robustness of primitive-lattice recovery to coordinate noise.
============================================================================
Companion to e1_supercell_safety.py. Backs the manuscript sentence that E1
"validates ... numerical robustness against DFT-level coordinate noise".

Motivation
----------
T1 proves R is invariant for a crystal and its EXACT supercell. But real inputs
(DFT relaxations, generated CIFs, rounded coordinates) carry small coordinate
noise. Algorithm 1 recovers the primitive lattice by matching same-species
translations within a coincidence tolerance `tol`. If a would-be supercell has
per-atom noise sigma, its internal translations are only approximate (off by
~sigma), so recovery collapses it to the primitive only when `tol` is large
enough to absorb the noise.

This experiment quantifies that tradeoff: for a grid of noise levels sigma and
tolerances tol, build an EXACT 2x2x2 supercell, add Gaussian coordinate noise
sigma, run recovery with `tol`, and check whether it still collapses the 8x cell
to the primitive.

Metric (per structure, per (sigma, tol))
  ratio = |det(recovered primitive of noisy supercell)|
        / |det(recovered primitive of the clean original)|
  ratio ~ 1  -> collapsed correctly to the primitive        (GOOD)
  ratio > 1  -> partial / no collapse (faithful to the noisy, lower-symmetry cell)
  ratio < 1  -> OVER-collapse: tol merged distinct atoms     (a tol-too-large error)

Takeaways
  * default tol=1e-4 is SHARP: it only collapses near-exact supercells, so it is
    faithful (a noisy near-supercell is a genuinely distinct, lower-symmetry
    structure) but not tolerant of rounding.
  * recovery stays correct up to sigma ~ tol; setting tol to a few x the expected
    coordinate noise recovers supercells robustly WITHOUT over-collapsing.

Outputs: figures/e1_t4_noise_robustness.json + .png/.svg/.pdf
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
from pymatgen.core import Structure

import e1_supercell_safety as e1
from xtaldist.lattice import primitive_lattice

warnings.filterwarnings("ignore")

_HERE = Path(__file__).parent
DEFAULT_FIGURES_DIR = _HERE / "figures"

SIGMAS = [0.0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]   # Angstrom
TOLS = [1e-4, 1e-3, 1e-2, 1e-1]                             # recovery tolerance
SUPERCELL = np.array([[2, 0, 0], [0, 2, 0], [0, 0, 2]])     # det = 8


def _prim_volume(structure: Structure, tol: float) -> float:
    prim = primitive_lattice(
        np.asarray(structure.lattice.matrix, float),
        np.mod(np.asarray(structure.frac_coords, float), 1.0),
        [s.specie.symbol for s in structure], tol=tol)
    return abs(np.linalg.det(prim))


def evaluate_structure(args) -> dict:
    row, seed = args
    rng = np.random.default_rng(seed)
    out = {"material_id": row["material_id"], "grid": {}, "error": None}
    try:
        s0 = e1.record_to_structure(row)
        v_prim = _prim_volume(s0, tol=1e-4)  # clean reference primitive volume
        if v_prim <= 0:
            out["error"] = "bad_reference"
            return out
        sc = e1.make_supercell(s0, SUPERCELL)          # exact 2x2x2
        base_cart = sc.cart_coords
        for sig in SIGMAS:
            noise = rng.normal(0.0, sig, base_cart.shape) if sig > 0 else 0.0
            noisy = Structure(sc.lattice, sc.species, base_cart + noise,
                              coords_are_cartesian=True)
            for tol in TOLS:
                try:
                    v = _prim_volume(noisy, tol=tol)
                    ratio = v / v_prim
                except Exception:
                    ratio = -1.0  # sentinel: recovery raised (numerical failure)
                out["grid"][f"{sig}|{tol}"] = ratio
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def aggregate(records, config):
    grid = {}  # (sigma,tol) -> list of ratios
    n_ok = 0
    for rec in records:
        if rec.get("error"):
            continue
        n_ok += 1
        for key, ratio in rec["grid"].items():
            grid.setdefault(key, []).append(ratio)

    table = {}
    for key, vals in grid.items():
        a = np.asarray(vals, float)
        a = a[~np.isnan(a)]
        n = a.size
        exc = a < 0.0                         # sentinel -1 => recovery raised
        valid = a[~exc]
        collapsed = (valid >= 0.9) & (valid <= 1.1)
        over = valid < 0.9
        kept = valid > 1.1
        table[key] = {
            "n": int(n),
            "frac_collapsed": float(collapsed.sum() / n) if n else float("nan"),
            "frac_kept_distinct": float(kept.sum() / n) if n else float("nan"),
            "frac_overcollapse": float(over.sum() / n) if n else float("nan"),
            "frac_failure": float(exc.sum() / n) if n else float("nan"),
            "median_ratio": float(np.median(valid)) if valid.size else float("nan"),
        }
    return {
        "experiment": "E1_T4_noise_robustness",
        "config": config,
        "sigmas": SIGMAS,
        "tols": TOLS,
        "n_structures_ok": n_ok,
        "table": table,
    }


def make_plot(res, out_stem: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sigmas = res["sigmas"]
    GREEN, STEEL, VERM = "#009E73", "#4E79A7", "#D55E00"
    x = np.arange(len(sigmas))
    xlabels = [("0\n(exact)" if s == 0 else f"{s:g}") for s in sigmas]

    plt.rcParams.update({"font.size": 13, "savefig.dpi": 200, "savefig.bbox": "tight"})
    fig, ax = plt.subplots(figsize=(7, 5))

    coll = np.array([100 * res["table"][f"{s}|0.0001"]["frac_collapsed"] for s in sigmas])
    kept = np.array([100 * res["table"][f"{s}|0.0001"]["frac_kept_distinct"] for s in sigmas])
    fail = np.array([100 * res["table"][f"{s}|0.0001"]["frac_failure"] for s in sigmas])
    ax.bar(x, coll, color=GREEN, label="collapsed to primitive")
    ax.bar(x, kept, bottom=coll, color=STEEL, label="kept as distinct structure")
    ax.bar(x, fail, bottom=coll + kept, color=VERM, label="numerical failure")
    ax.set_xticks(x); ax.set_xticklabels(xlabels)
    ax.set_xlabel("injected coordinate noise $\sigma$  ($\AA$)")
    ax.set_ylabel("% of structures")
    ax.set_ylim(0, 118)
    ax.legend(frameon=False, loc="upper right", fontsize=11)
    ax.grid(axis="y", color="#DDDDDD", lw=0.8); ax.set_axisbelow(True)

    for ext in (".png", ".svg", ".pdf"):
        fig.savefig(out_stem.with_suffix(ext))
    plt.close(fig)
    print(f"[plot] wrote {out_stem}.png / .svg / .pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", type=Path, default=e1.DEFAULT_PARQUET)
    ap.add_argument("--n-structures", type=int, default=300)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    args = ap.parse_args()
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    rows = e1.load_sample(args.parquet, args.n_structures, args.seed)
    print(f"[T4] loaded {len(rows)} structures")
    tasks = [(row, args.seed + i) for i, row in enumerate(rows)]
    if args.n_jobs == 1:
        records = [evaluate_structure(t) for t in tasks]
    else:
        import multiprocessing as mp
        with mp.Pool(args.n_jobs) as pool:
            records = pool.map(evaluate_structure, tasks, chunksize=2)
    print(f"[T4] evaluated {len(records)} structures in {time.time()-t0:.1f}s "
          f"({args.n_jobs} jobs); grid = {len(SIGMAS)}σ × {len(TOLS)}tol")

    config = {"parquet": str(args.parquet), "split": args.parquet.stem,
              "n_structures": args.n_structures, "seed": args.seed,
              "supercell": "2x2x2", "wall_time_s": round(time.time() - t0, 1)}
    res = aggregate(records, config)
    out = args.figures_dir / "e1_t4_noise_robustness.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"[T4] wrote {out}")

    # console summary: % collapsed to primitive, for each (sigma, tol)
    print(f"\n===== T4 SUMMARY ({res['n_structures_ok']} structures) =====")
    print("% of 2x2x2 supercells collapsed back to the correct primitive:")
    print("sigma\\tol   " + "  ".join(f"{t:>9g}" for t in TOLS))
    for s in SIGMAS:
        cells = "  ".join(f"{100*res['table'][f'{s}|{t}']['frac_collapsed']:8.1f}%" for t in TOLS)
        print(f"{s:<10g} {cells}")
    print("\noutcome breakdown at default tol=1e-4 (collapsed / kept-distinct / failure):")
    for s in SIGMAS:
        t = res["table"][f"{s}|0.0001"]
        print(f"  sigma={s:<7g} {100*t['frac_collapsed']:5.1f}% / "
              f"{100*t['frac_kept_distinct']:5.1f}% / {100*t['frac_failure']:5.1f}%")

    make_plot(res, args.figures_dir / "e1_t4_noise_robustness")


if __name__ == "__main__":
    main()

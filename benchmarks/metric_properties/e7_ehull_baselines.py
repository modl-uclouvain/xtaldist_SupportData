"""E7 supplement -- energy-above-hull correlation under all classical baselines.

The published T2 result (e7_polymorph.json, pooled Spearman rho = 0.259 on
14,532 distance-to-ground-state pairs) is R-only.  This script replays the
identical 4,000-formula selection (same rng draw sequence: T1 consumes one
choice over multi2, T2 the next over multi3) and scores the same
distance-to-ground-state pairs under every classical baseline descriptor of
e7_baselines, so the correlation can be compared across descriptors on the
same pairs.

Per-structure descriptors are cached within each formula group, so the
ground-state descriptor is computed once per group rather than once per pair.

Outputs:
  figures/e7_ehull_baselines.json
  figures/e7_ehull_baselines.{pdf,png,svg}   (pooled-rho bar chart)

Usage (SLURM, ~30-60 min on 128 cores; SOAP dominates):
  python e7_ehull_baselines.py --n-jobs 128
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np

import e1_supercell_safety as e1
import e7_polymorph as e7
from e7_baselines import XTALDIST_BASELINES

warnings.filterwarnings("ignore")

_HERE = Path(__file__).parent
DEFAULT_FIGURES_DIR = _HERE / "figures"

# Coulomb padding must cover the largest structure in a pair; pair distances
# are invariant to the padding size, so a generous fixed value is safe.
COULOMB_NMAX = 120


def _make_rep(name: str):
    from xtaldist.baselines import get_baseline
    kw = {"n_atoms_max": COULOMB_NMAX} if name.startswith("coulomb") else {}
    return get_baseline(name, **kw)


def worker(args) -> dict:
    group, k, k_lat = args
    out = {"pairs": [], "formula": None, "error": None}
    try:
        ehull = np.array([g["energy_above_hull"] for g in group], float)
        if not np.all(np.isfinite(ehull)) or np.ptp(ehull) <= 0:
            out["error"] = "degenerate_ehull"
            return out
        i0 = int(np.argmin(ehull))
        s0 = e1.record_to_structure(group[i0])
        d0 = e7.descriptor(s0, k, k_lat)
        out["formula"] = s0.composition.reduced_formula

        reps = {name: _make_rep(name) for name in XTALDIST_BASELINES}
        cache: dict = {}

        def vec(name, s, tag):
            key = (name, tag)
            if key not in cache:
                cache[key] = np.asarray(
                    reps[name].blocks(s)["total"], float).ravel()
            return cache[key]

        for j, g in enumerate(group):
            if j == i0:
                continue
            sj = e1.record_to_structure(g)
            rec = {"dE": float(ehull[j] - ehull[i0]),
                   "R": e7.pair_distances(
                       d0, e7.descriptor(sj, k, k_lat))["d_R"]}
            for name in XTALDIST_BASELINES:
                try:
                    reps[name].prepare_path(s0, sj)
                except Exception:  # noqa: BLE001
                    pass
                try:
                    a = vec(name, s0, "gs")
                    b = vec(name, sj, j)
                    rec[name] = (float(np.linalg.norm(a - b))
                                 if a.shape == b.shape else float("nan"))
                except Exception:  # noqa: BLE001
                    rec[name] = float("nan")
            out["pairs"].append(rec)
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def _agg(a: np.ndarray) -> dict:
    if a.size == 0:
        return {"n": 0}
    return {"n": int(a.size), "mean": float(np.mean(a)),
            "median": float(np.median(a)),
            "frac_positive": float(np.mean(a > 0)),
            "q25": float(np.percentile(a, 25)),
            "q75": float(np.percentile(a, 75))}


def main():
    ap = argparse.ArgumentParser(
        description="E7 T2 baselines: Delta E_hull correlation scan")
    ap.add_argument("--parquet-dir", type=Path,
                    default=e7.DEFAULT_PARQUET_DIR)
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--k-lat", type=int, default=100)
    ap.add_argument("--t1-formulas", type=int, default=1500)
    ap.add_argument("--t2-formulas", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    ap.add_argument("--tag", type=str, default="")
    args = ap.parse_args()
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    records = e7.load_records(args.parquet_dir, args.splits)
    groups = e7.group_by_formula(records)
    multi2 = [g for g in groups.values() if len(g) >= 2]
    multi3 = [g for g in groups.values() if len(g) >= 3]
    print(f"[E7-T2B] {len(records):,} structures, {len(multi3):,} "
          f"formulas with >=3 polymorphs")

    rng = np.random.default_rng(args.seed)
    rng.choice(len(multi2), size=min(args.t1_formulas, len(multi2)),
               replace=False)                                  # T1 draw
    sel = [multi3[i] for i in rng.choice(
        len(multi3), size=min(args.t2_formulas, len(multi3)),
        replace=False)]                                        # T2 draw

    if args.n_jobs == 1:
        recs = [worker(t) for t in
                ((g, args.k, args.k_lat) for g in sel)]
    else:
        import multiprocessing as mp
        with mp.Pool(args.n_jobs) as pool:
            recs = pool.map(worker,
                            [(g, args.k, args.k_lat) for g in sel],
                            chunksize=2)

    good = [r for r in recs if not r.get("error") and r["pairs"]]
    all_pairs = [p for r in good for p in r["pairs"]]
    names = ["R"] + list(XTALDIST_BASELINES)

    from scipy.stats import pearsonr, spearmanr
    per_desc = {}
    for name in names:
        d = np.array([p[name] for p in all_pairs], float)
        e = np.array([p["dE"] for p in all_pairs], float)
        ok = np.isfinite(d) & np.isfinite(e)
        rho, rho_p = spearmanr(d[ok], e[ok]) if ok.sum() > 2 else (np.nan,) * 2
        r, r_p = pearsonr(d[ok], e[ok]) if ok.sum() > 2 else (np.nan,) * 2
        rhos = np.array(
            [spearmanr([p[name] for p in r["pairs"]],
                       [p["dE"] for p in r["pairs"]])[0]
             for r in good
             if len(r["pairs"]) >= e7.MIN_POINTS_PER_FORMULA
             and np.all(np.isfinite([p[name] for p in r["pairs"]]))],
            float)
        per_desc[name] = {
            "label": name,
            "n_pairs": int(ok.sum()),
            "pooled_spearman": float(rho), "pooled_spearman_p": float(rho_p),
            "pooled_pearson": float(r), "pooled_pearson_p": float(r_p),
            "per_formula_rho": _agg(rhos[np.isfinite(rhos)]),
        }
        pf = per_desc[name]["per_formula_rho"]
        print(f"  {name:22s} pooled rho={rho:+.3f} r={r:+.3f}  "
              f"per-formula rho med={pf.get('median', float('nan')):+.3f} "
              f"(n={pf['n']})")

    results = {
        "experiment": "E7_T2_ehull_baselines",
        "config": {"parquet_dir": str(args.parquet_dir), "splits": args.splits,
                   "k": args.k, "k_lat": args.k_lat, "seed": args.seed,
                   "t2_formulas": args.t2_formulas,
                   "min_points_per_formula": e7.MIN_POINTS_PER_FORMULA,
                   "note": "distance-to-ground-state vs Delta E_hull on the "
                           "identical pairs as e7_polymorph T2; Alex-MP-20 "
                           "clips e_above_hull to [0, 0.1] eV/atom"},
        "n_formulas_scored": len(good),
        "n_errors": len(recs) - len(good),
        "n_pairs_pooled": len(all_pairs),
        "per_descriptor": per_desc,
        "wall_time_s": round(time.time() - t_start, 1),
    }
    tag = args.tag
    out = args.figures_dir / f"e7_ehull_baselines{tag}.json"
    with open(out, "w") as fh:
        json.dump(results, fh, indent=1)
    print(f"Wrote {out}  ({len(all_pairs):,} pairs, "
          f"{len(recs)-len(good)} errors)")

    # ---- bar figure ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = sorted(names, key=lambda n: per_desc[n]["pooled_spearman"])
    vals = [per_desc[n]["pooled_spearman"] for n in order]
    labels = {"R": "$R$", "soap": "SOAP (full)",
              "soap_geo": "SOAP (geometry only)",
              "soap_mu1nu1": "SOAP ($\\mu_1\\nu_1$)",
              "soap_mu2": "SOAP ($\\mu_2$)",
              "soap_mu2_z": "SOAP ($\\mu_2$+$Z$)",
              "soap_crossover": "SOAP (crossover)",
              "coulomb_matrix": "Coulomb (eigenspectrum)",
              "coulomb_matrix_sorted": "Coulomb (sorted L2)",
              "xrd_pattern": "XRD pattern",
              "geometric_amd": "Geometric AMD",
              "random": "Random null"}
    colors = ["#b2182b" if n == "R" else "#2166ac" for n in order]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.barh(range(len(order)), vals, color=colors)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([labels.get(n, n) for n in order], fontsize=9)
    ax.set_xlabel("pooled Spearman $\\rho$ (distance to ground state "
                  "vs $\\Delta E_{\\mathrm{hull}}$)")
    ax.axvline(0, c="0.4", lw=0.8)
    ax.set_title(f"Polymorph stability correlation, "
                 f"{len(all_pairs):,} pairs / {len(good):,} formulas")
    fig.tight_layout()
    for ext in ("pdf", "png", "svg"):
        fig.savefig(args.figures_dir / f"e7_ehull_baselines{tag}.{ext}",
                    dpi=200)
    print(f"Wrote figure e7_ehull_baselines{tag}.{{pdf,png,svg}}")


if __name__ == "__main__":
    main()

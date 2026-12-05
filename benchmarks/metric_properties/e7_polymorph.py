#!/usr/bin/env python3
"""
E7: Well-posed polymorph tasks  (Theoretical Properties suite)
============================================================================
Manuscript reference: paper_v1.tex, Section "Well-posed polymorph tasks (E7)"
(\\label{sec:polymorphs}) and Fig.~\\ref{fig:polymorph}.

Why these tasks
---------------
Framing polymorph discrimination as a binary "same vs different" ROC problem is
ill-posed: structure distance is continuous and there is no natural threshold.
E7 replaces it with three tasks that have well-defined success criteria.

  T1  Near-duplicate detection.
      positives = a structure vs a perturbed copy of itself (random symmetric
                  strain up to 2% volume change + coordinate noise
                  sigma_pos <= 0.01 A) -- the same material, measured twice
      negatives = a structure vs a *genuinely different* polymorph of the same
                  formula
      We report precision/recall and average precision (AP) for canonical R,
      geometry-only AMD and an XRD (d_hkl peak-position) distance, plus the AP
      of each individual block of R so the mechanism is visible.

      Care: two entries sharing a reduced formula are not automatically
      different structures (the dataset contains re-relaxations, supercells and
      duplicates). Candidate negatives are screened with a StructureMatcher and
      discarded when the two "polymorphs" are actually the same structure --
      otherwise the negatives would be polluted with true positives and the
      task would be ill-posed in a different way.

  T2  Energy-above-hull correlation (exploratory).
      For formulas with >=3 polymorphs, Spearman rho between the R-distance to
      the ground state and E_hull, aggregated over formulas. The manuscript is
      explicit that this is a probe of the geometry-energy relationship, not a
      pass/fail test of R: for same-formula polymorphs the chemical block is
      identical, so the distance is essentially geometric, and geometry is not
      energy.

      Caveat recorded in the output: Alex-MP-20 clips E_hull to [0, 0.1]
      eV/atom, so every structure is already near the hull and the energy axis
      is compressed. This attenuates any correlation and must be stated.

  T3  Retrieval.
      Perturb a query (strain up to sigma_lat, coordinate noise up to
      sigma_pos), rank it against a large database, and report MRR, top-1 and
      top-10 as a function of perturbation magnitude.

Distances compared
------------------
  d_R    canonical R: the unweighted mean over the four scale-normalised blocks
         (geometric AMD, chemical AMD, primitive-lattice AMD, Gaussian) of the
         per-block L-infinity difference. Equal weights are used deliberately:
         no weight is tuned on the task. Per-block APs are reported separately.
  d_geo  geometry-only AMD (the scale-normalised geometric block alone).
  d_XRD  XRD-like: L-infinity difference of the leading d_hkl spacings,
         normalised by the largest spacing (scale-invariant peak positions).

Outputs: figures/e7_polymorph.json
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from collections import Counter, defaultdict
from functools import reduce
from math import gcd
from pathlib import Path

import numpy as np
from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher

import e1_supercell_safety as e1
import e2_continuity as e2
from xtaldist.reciprocal import compute_dhkl

warnings.filterwarnings("ignore")

_HERE = Path(__file__).parent
DEFAULT_FIGURES_DIR = _HERE / "figures"
def _default_parquet_dir() -> Path:
    """Alex-MP-20 directory. $ALEX_MP20_DIR, else <repo>/data/alex_mp_20/."""
    env = os.environ.get("ALEX_MP20_DIR")
    return Path(env) if env else _HERE.parents[1] / "data" / "alex_mp_20"


DEFAULT_PARQUET_DIR = _default_parquet_dir()

R_BLOCKS = ["geo_shape", "chem_on", "lat_shape", "gaussian"]
N_DHKL = 40           # number of leading d_hkl spacings for the XRD distance
DHKL_DMIN = 0.8       # resolution cutoff (A)

# T1 perturbation ("extreme experimental uncertainty" regime of the manuscript)
T1_STRAIN = 0.02      # max fractional volume change
T1_SIGMA_POS = 0.01   # A
# T3 perturbation levels (sigma_lat, sigma_pos) -- up to the perovskite regime
T3_LEVELS = [(0.0, 0.0), (0.005, 0.01), (0.01, 0.02), (0.02, 0.05)]

# Minimum number of non-ground-state polymorphs for a per-formula Spearman rho
# to be meaningful. With 2 points rho is always exactly +-1, so formulas with
# exactly 3 polymorphs (the manuscript's stated minimum) cannot support a
# per-formula correlation; they still contribute to the pooled statistic.
MIN_POINTS_PER_FORMULA = 4


# ─────────────────────────────────────────────────────────────────────────────
# Data / grouping
# ─────────────────────────────────────────────────────────────────────────────
def reduced_formula_key(atomic_numbers) -> tuple:
    c = Counter(int(z) for z in atomic_numbers)
    vals = list(c.values())
    g = reduce(gcd, vals)
    return tuple(sorted((el, n // g) for el, n in c.items()))


def load_records(parquet_dir: Path, splits, columns=None) -> list[dict]:
    import pyarrow.parquet as pq
    cols = columns or ["positions", "cell", "atomic_numbers", "material_id",
                       "energy_above_hull", "space_group"]
    out = []
    for split in splits:
        p = parquet_dir / f"{split}.parquet"
        if not p.exists():
            continue
        for batch in pq.read_table(p, columns=cols).to_batches():
            for row in batch.to_pylist():
                row["split"] = split
                out.append(row)
    return out


def group_by_formula(records) -> dict:
    groups = defaultdict(list)
    for r in records:
        groups[reduced_formula_key(r["atomic_numbers"])].append(r)
    return groups


# ─────────────────────────────────────────────────────────────────────────────
# Perturbation and descriptors
# ─────────────────────────────────────────────────────────────────────────────
def perturb(structure: Structure, rng: np.random.Generator,
            strain_max: float, sigma_pos: float) -> Structure:
    """Random symmetric strain (bounded volume change) + coordinate noise."""
    cell = np.asarray(structure.lattice.matrix, float)
    if strain_max > 0:
        E = rng.normal(0.0, 1.0, (3, 3))
        E = 0.5 * (E + E.T)
        nrm = np.max(np.abs(E))
        if nrm > 0:
            E *= (strain_max / 3.0) / nrm    # keep |dV/V| ~< strain_max
        cell = cell @ (np.eye(3) + E)
    cart = np.asarray(structure.cart_coords, float)
    if sigma_pos > 0:
        cart = cart + rng.normal(0.0, sigma_pos, cart.shape)
    return Structure(cell, structure.species, cart, coords_are_cartesian=True)


def dhkl_signature(structure: Structure, n: int = N_DHKL) -> np.ndarray:
    """Scale-invariant XRD peak positions: leading d_hkl, divided by the largest."""
    d, _ = compute_dhkl(structure, d_min=DHKL_DMIN)
    if d.size == 0:
        return np.ones(n)
    d = d[:n]
    if d.size < n:
        d = np.pad(d, (0, n - d.size), constant_values=d[-1])
    return d / d[0]


def descriptor(structure: Structure, k: int, k_lat: int) -> dict:
    """All blocks needed by E7 for one structure."""
    b = e2.compute_blocks(structure, k, k_lat, with_gaussian=True)
    out = {blk: np.asarray(b[blk], float) for blk in R_BLOCKS}
    out["dhkl"] = dhkl_signature(structure)
    return out


def _dinf(a, b) -> float:
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))


def pair_distances(d1: dict, d2: dict) -> dict:
    """The three compared distances plus the individual block distances."""
    per_block = {blk: _dinf(d1[blk], d2[blk]) for blk in R_BLOCKS}
    return {
        "d_R": float(np.mean([per_block[b] for b in R_BLOCKS])),
        "d_geo": per_block["geo_shape"],
        "d_XRD": _dinf(d1["dhkl"], d2["dhkl"]),
        **{f"block_{b}": per_block[b] for b in R_BLOCKS},
    }


# ─────────────────────────────────────────────────────────────────────────────
# Precision / recall (near-duplicate detection: small distance => positive)
# ─────────────────────────────────────────────────────────────────────────────
def pr_curve(pos: np.ndarray, neg: np.ndarray) -> dict:
    """PR curve and average precision for 'distance below threshold => same'."""
    pos = np.asarray(pos, float); neg = np.asarray(neg, float)
    scores = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(pos.size), np.zeros(neg.size)])
    order = np.argsort(scores, kind="mergesort")     # ascending distance
    labels = labels[order]
    tp = np.cumsum(labels)
    fp = np.cumsum(1.0 - labels)
    precision = tp / np.maximum(tp + fp, 1e-12)
    recall = tp / max(pos.size, 1)
    # average precision = sum over positives of precision at that rank
    ap = float(np.sum(precision * labels) / max(pos.size, 1))
    # best F1 and the threshold achieving it
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    ibest = int(np.argmax(f1))
    thr = np.sort(scores)[ibest]
    return {
        "average_precision": ap,
        "best_f1": float(f1[ibest]),
        "threshold_at_best_f1": float(thr),
        "precision_at_full_recall": float(precision[-1]),
        "curve": {"recall": recall[::max(1, len(recall) // 300)].tolist(),
                  "precision": precision[::max(1, len(precision) // 300)].tolist()},
        "n_pos": int(pos.size), "n_neg": int(neg.size),
    }


# ─────────────────────────────────────────────────────────────────────────────
# T1 worker
# ─────────────────────────────────────────────────────────────────────────────
def t1_worker(args) -> dict:
    group, k, k_lat, seed, screen = args
    rng = np.random.default_rng(seed)
    out = {"positives": [], "negatives": [], "n_screened_out": 0, "error": None,
           "geo_blind_negatives": []}
    try:
        s0 = e1.record_to_structure(group[0])
        d0 = descriptor(s0, k, k_lat)

        # positive: the same material, perturbed
        sp = perturb(s0, rng, T1_STRAIN, T1_SIGMA_POS)
        dp = descriptor(sp, k, k_lat)
        rec = pair_distances(d0, dp)
        rec["material_id"] = group[0]["material_id"]
        out["positives"].append(rec)

        # negatives: genuinely different polymorphs of the same formula
        sm = StructureMatcher(primitive_cell=True, scale=False) if screen else None
        for g in group[1:3]:                      # at most two negatives per formula
            s1 = e1.record_to_structure(g)
            if sm is not None and sm.fit(s0, s1):
                out["n_screened_out"] += 1        # actually the same structure
                continue
            d1 = descriptor(s1, k, k_lat)
            rec = pair_distances(d0, d1)
            rec["material_id"] = f"{group[0]['material_id']}|{g['material_id']}"
            out["negatives"].append(rec)
            if rec["d_geo"] < 1e-10 <= rec["d_R"]:
                out["geo_blind_negatives"].append(
                    {"pair": rec["material_id"], "d_geo": rec["d_geo"],
                     "d_R": rec["d_R"]})
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


# ─────────────────────────────────────────────────────────────────────────────
# T2 worker
# ─────────────────────────────────────────────────────────────────────────────
def t2_worker(args) -> dict:
    group, k, k_lat = args
    out = {"error": None}
    try:
        ehull = np.array([g["energy_above_hull"] for g in group], float)
        if not np.all(np.isfinite(ehull)) or np.ptp(ehull) <= 0:
            out["error"] = "degenerate_ehull"
            return out
        i0 = int(np.argmin(ehull))                       # ground state
        s0 = e1.record_to_structure(group[i0])
        d0 = descriptor(s0, k, k_lat)
        ds, es = [], []
        for j, g in enumerate(group):
            if j == i0:
                continue
            dj = descriptor(e1.record_to_structure(g), k, k_lat)
            ds.append(pair_distances(d0, dj)["d_R"])
            es.append(ehull[j] - ehull[i0])
        if len(ds) < 2:
            out["error"] = "too_few"
            return out
        from scipy.stats import spearmanr
        rho, p = spearmanr(ds, es)
        # A per-formula Spearman rho over only 2 non-ground-state points is
        # always exactly +-1 and therefore meaningless; flag it so the
        # aggregate can be restricted to formulas with enough points.
        out.update({"n_polymorphs": len(group), "n_points": len(ds),
                    "rho": float(rho), "p_value": float(p),
                    "degenerate_rho": len(ds) < MIN_POINTS_PER_FORMULA,
                    "d_to_gs": ds, "dE_hull": es,
                    "formula": e1.record_to_structure(group[i0]).composition.reduced_formula})
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


# ─────────────────────────────────────────────────────────────────────────────
# T3: descriptor for the retrieval database
# ─────────────────────────────────────────────────────────────────────────────
def t3_db_worker(args):
    row, k, k_lat = args
    try:
        d = descriptor(e1.record_to_structure(row), k, k_lat)
        return np.concatenate([d[b] for b in R_BLOCKS]).astype(np.float32)
    except Exception:  # noqa: BLE001
        return None


def t3_query_worker(args):
    row, k, k_lat, seed, levels = args
    rng = np.random.default_rng(seed)
    try:
        s0 = e1.record_to_structure(row)
        out = {}
        for (slat, spos) in levels:
            sp = perturb(s0, rng, slat, spos) if (slat or spos) else s0
            d = descriptor(sp, k, k_lat)
            out[f"{slat}|{spos}"] = np.concatenate(
                [d[b] for b in R_BLOCKS]).astype(np.float32)
        return out
    except Exception:  # noqa: BLE001
        return None


def block_slices(k: int, k_lat: int) -> list[tuple[int, int]]:
    """Index ranges of the concatenated descriptor, one per block of R."""
    sizes = [k, k, k_lat, 5]     # geo, chem, lat, gaussian(DEFAULT_SIGMAS)
    out, off = [], 0
    for s in sizes:
        out.append((off, off + s)); off += s
    return out


def rank_query(DB: np.ndarray, q: np.ndarray, slices, chunk: int = 20000):
    """Rank every DB row against q with the mean-of-per-block-Linf distance."""
    n = DB.shape[0]
    dist = np.empty(n, dtype=np.float32)
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        diff = np.abs(DB[a:b] - q[None, :])
        acc = np.zeros(b - a, dtype=np.float32)
        for (lo, hi) in slices:
            acc += diff[:, lo:hi].max(axis=1)
        dist[a:b] = acc / len(slices)
    return dist


# ─────────────────────────────────────────────────────────────────────────────
# main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="E7: well-posed polymorph tasks")
    ap.add_argument("--parquet-dir", type=Path, default=DEFAULT_PARQUET_DIR)
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--tasks", nargs="+", default=["t1", "t2", "t3"])
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--k-lat", type=int, default=100)
    ap.add_argument("--t1-formulas", type=int, default=1500)
    ap.add_argument("--t2-formulas", type=int, default=2000)
    ap.add_argument("--t3-db", type=int, default=100000)
    ap.add_argument("--t3-queries", type=int, default=300)
    ap.add_argument("--no-screen", action="store_true",
                    help="skip the duplicate screening of T1 negatives")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    ap.add_argument("--tag", type=str, default="")
    args = ap.parse_args()
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    print(f"[E7] loading {args.splits} ...")
    records = load_records(args.parquet_dir, args.splits)
    groups = group_by_formula(records)
    multi2 = [g for g in groups.values() if len(g) >= 2]
    multi3 = [g for g in groups.values() if len(g) >= 3]
    print(f"[E7] {len(records):,} structures · {len(groups):,} reduced formulas · "
          f"{len(multi2):,} with >=2 polymorphs · {len(multi3):,} with >=3 "
          f"({time.time()-t_start:.0f}s)")

    rng = np.random.default_rng(args.seed)
    results = {"experiment": "E7_polymorph_tasks", "config": {
        "parquet_dir": str(args.parquet_dir), "splits": args.splits,
        "k": args.k, "k_lat": args.k_lat, "seed": args.seed,
        "t1": {"strain_max": T1_STRAIN, "sigma_pos": T1_SIGMA_POS,
               "n_formulas": args.t1_formulas, "screened": not args.no_screen},
        "t2": {"n_formulas": args.t2_formulas,
               "ehull_caveat": "Alex-MP-20 clips energy_above_hull to [0, 0.1] eV/atom"},
        "t3": {"db_size": args.t3_db, "n_queries": args.t3_queries,
               "levels": T3_LEVELS},
        "dataset": {"n_structures": len(records), "n_formulas": len(groups),
                    "n_formulas_ge2": len(multi2), "n_formulas_ge3": len(multi3)},
    }}

    def run_pool(fn, tasks, chunksize=1):
        if args.n_jobs == 1:
            return [fn(t) for t in tasks]
        import multiprocessing as mp
        with mp.Pool(args.n_jobs) as pool:
            return pool.map(fn, tasks, chunksize=chunksize)

    # ---------------- T1 ----------------
    if "t1" in args.tasks:
        t0 = time.time()
        sel = [multi2[i] for i in rng.choice(len(multi2),
               size=min(args.t1_formulas, len(multi2)), replace=False)]
        recs = run_pool(t1_worker,
                        [(g, args.k, args.k_lat, args.seed + i, not args.no_screen)
                         for i, g in enumerate(sel)], chunksize=2)
        pos = [p for r in recs for p in r["positives"]]
        neg = [n for r in recs for n in r["negatives"]]
        screened = sum(r["n_screened_out"] for r in recs)
        blind = [b for r in recs for b in r["geo_blind_negatives"]]
        t1 = {"n_formulas_used": len(sel), "n_positives": len(pos),
              "n_negatives": len(neg), "n_negatives_screened_out": screened,
              "n_errors": sum(1 for r in recs if r["error"]),
              "geo_blind_negatives": blind[:50],
              "n_geo_blind_negatives": len(blind), "metrics": {}}
        for key in ["d_R", "d_geo", "d_XRD"] + [f"block_{b}" for b in R_BLOCKS]:
            t1["metrics"][key] = pr_curve(np.array([p[key] for p in pos]),
                                          np.array([n[key] for n in neg]))
        t1["raw"] = {k2: {"pos": [p[k2] for p in pos], "neg": [n[k2] for n in neg]}
                     for k2 in ["d_R", "d_geo", "d_XRD"]}
        t1["wall_time_s"] = round(time.time() - t0, 1)
        results["t1"] = t1
        m = t1["metrics"]
        print(f"\n[T1] near-duplicate detection  "
              f"({t1['n_positives']} pos / {t1['n_negatives']} neg; "
              f"{screened} candidate negatives screened out as duplicates)")
        for key in ["d_R", "d_geo", "d_XRD"]:
            print(f"     {key:8s} AP={m[key]['average_precision']:.4f}  "
                  f"best_F1={m[key]['best_f1']:.4f}")
        for b in R_BLOCKS:
            print(f"       block {b:10s} AP={m['block_'+b]['average_precision']:.4f}")
        if blind:
            print(f"     geometry-blind negatives (d_geo~0 but R separates): {len(blind)}")

    # ---------------- T2 ----------------
    if "t2" in args.tasks:
        t0 = time.time()
        sel = [multi3[i] for i in rng.choice(len(multi3),
               size=min(args.t2_formulas, len(multi3)), replace=False)]
        recs = run_pool(t2_worker, [(g, args.k, args.k_lat) for g in sel], chunksize=2)
        good = [r for r in recs if not r.get("error")]
        # per-formula rho only where it is statistically meaningful
        usable = [r for r in good
                  if not r["degenerate_rho"] and np.isfinite(r["rho"])]
        rhos = np.array([r["rho"] for r in usable])
        allx = np.array([x for r in good for x in r["d_to_gs"]])
        ally = np.array([y for r in good for y in r["dE_hull"]])
        from scipy.stats import spearmanr
        pooled = spearmanr(allx, ally) if allx.size > 2 else (np.nan, np.nan)

        def _agg(a):
            if a.size == 0:
                return {"n": 0}
            return {"n": int(a.size), "mean": float(np.mean(a)),
                    "median": float(np.median(a)), "std": float(np.std(a)),
                    "frac_positive": float(np.mean(a > 0)),
                    "q25": float(np.percentile(a, 25)),
                    "q75": float(np.percentile(a, 75))}

        results["t2"] = {
            "n_formulas_used": len(sel), "n_formulas_scored": len(good),
            "n_errors": len(recs) - len(good),
            "min_points_per_formula": MIN_POINTS_PER_FORMULA,
            "n_formulas_degenerate_rho": sum(1 for r in good if r["degenerate_rho"]),
            "per_formula_rho": _agg(rhos),
            "pooled_rho": float(pooled[0]), "pooled_p": float(pooled[1]),
            "n_pairs_pooled": int(allx.size),
            "rho_values": rhos.tolist(),
            "scatter": {"d_to_gs": allx[:5000].tolist(),
                        "dE_hull": ally[:5000].tolist()},
            "caveats": [
                "Alex-MP-20 clips energy_above_hull to [0, 0.1] eV/atom, so every "
                "structure is already near the hull and the energy axis is "
                "compressed; this attenuates any correlation.",
                f"A per-formula Spearman rho needs >= {MIN_POINTS_PER_FORMULA} "
                "non-ground-state polymorphs to be meaningful (with 2 points it is "
                "always exactly +-1), so formulas with exactly 3 polymorphs are "
                "excluded from the per-formula aggregate but retained in the pooled "
                "statistic.",
            ],
            "wall_time_s": round(time.time() - t0, 1),
        }
        r2 = results["t2"]; pf = r2["per_formula_rho"]
        print(f"\n[T2] E_hull correlation (exploratory; {r2['n_formulas_scored']} formulas)")
        if pf["n"]:
            print(f"     per-formula Spearman rho (>= {MIN_POINTS_PER_FORMULA} points, "
                  f"n={pf['n']}): mean={pf['mean']:+.3f} median={pf['median']:+.3f} "
                  f"IQR=[{pf['q25']:+.3f},{pf['q75']:+.3f}] frac>0={100*pf['frac_positive']:.1f}%")
        print(f"     excluded as degenerate (only 2 points -> rho=+-1): "
              f"{r2['n_formulas_degenerate_rho']}")
        print(f"     pooled rho={r2['pooled_rho']:+.3f} (p={r2['pooled_p']:.2e}, "
              f"n={r2['n_pairs_pooled']} pairs)")
        print("     NOTE: Alex-MP-20 clips E_hull to [0, 0.1] eV/atom -> compressed energy axis")

    # ---------------- T3 ----------------
    if "t3" in args.tasks:
        t0 = time.time()
        idx = rng.choice(len(records), size=min(args.t3_db, len(records)),
                         replace=False)
        db_rows = [records[i] for i in idx]
        print(f"\n[T3] building retrieval database: {len(db_rows):,} structures ...")
        vecs = run_pool(t3_db_worker, [(r, args.k, args.k_lat) for r in db_rows],
                        chunksize=8)
        keep = [i for i, v in enumerate(vecs) if v is not None]
        DB = np.stack([vecs[i] for i in keep])
        db_rows = [db_rows[i] for i in keep]
        print(f"[T3] database ready: {DB.shape} ({time.time()-t0:.0f}s)")

        qsel = rng.choice(len(db_rows), size=min(args.t3_queries, len(db_rows)),
                          replace=False)
        qres = run_pool(t3_query_worker,
                        [(db_rows[i], args.k, args.k_lat, args.seed + 9000 + j,
                          T3_LEVELS) for j, i in enumerate(qsel)], chunksize=2)
        slices = block_slices(args.k, args.k_lat)
        per_level = {}
        for (slat, spos) in T3_LEVELS:
            key = f"{slat}|{spos}"
            ranks = []
            for j, i in enumerate(qsel):
                if qres[j] is None or key not in qres[j]:
                    continue
                d = rank_query(DB, qres[j][key], slices)
                rank = int(np.sum(d < d[i]) + 1)   # rank of the true structure
                ranks.append(rank)
            ranks = np.array(ranks, float)
            per_level[key] = {
                "sigma_lat": slat, "sigma_pos": spos, "n_queries": int(ranks.size),
                "MRR": float(np.mean(1.0 / ranks)) if ranks.size else None,
                "top1": float(np.mean(ranks <= 1)) if ranks.size else None,
                "top10": float(np.mean(ranks <= 10)) if ranks.size else None,
                "median_rank": float(np.median(ranks)) if ranks.size else None,
            }
        results["t3"] = {"db_size": int(DB.shape[0]), "n_queries": int(len(qsel)),
                         "per_level": per_level,
                         "wall_time_s": round(time.time() - t0, 1)}
        print(f"[T3] retrieval against {DB.shape[0]:,} structures, "
              f"{len(qsel)} queries")
        print(f"     {'sigma_lat':>9} {'sigma_pos':>9} {'MRR':>7} {'top-1':>7} {'top-10':>7}")
        for key, v in per_level.items():
            print(f"     {v['sigma_lat']:9.3f} {v['sigma_pos']:9.3f} "
                  f"{v['MRR']:7.4f} {100*v['top1']:6.1f}% {100*v['top10']:6.1f}%")

    results["config"]["wall_time_s"] = round(time.time() - t_start, 1)
    out = args.figures_dir / f"e7_polymorph{args.tag}.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\n[E7] wrote {out}  (total {results['config']['wall_time_s']}s)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
E7 --- extended baseline comparison for near-duplicate detection (Task 1).
============================================================================
Companion to e7_polymorph.py. Uses the baseline representations shipped with
the package, ``xtaldist.baselines``, rather than any local reimplementation, so
that the comparison is against the reference implementations.

The task is unchanged (E7 Task 1): positives are a structure vs.\ a perturbed
copy of itself (random symmetric strain up to 2% volume + coordinate noise
sigma_pos = 0.01 A); negatives are a structure vs.\ a genuinely different
polymorph of the same formula, screened so that dataset duplicates do not
pollute the negative set. Only the set of scored distances changes.

Baselines (all from ``xtaldist.baselines``)
-------------------------------------------
  SOAP, six variants   soap, soap_geo, soap_mu1nu1, soap_mu2,
                       soap_mu2_z, soap_crossover
  Coulomb matrix       coulomb_matrix (eigenspectrum),
                       coulomb_matrix_sorted (sorted L2)
  XRD pattern          xrd_pattern
  Geometric AMD        geometric_amd
  Random null          random
plus canonical R computed as in e7_polymorph.py.

Distance convention: Euclidean on the ``"total"`` feature block, matching
``compute_euclidean_distance_matrix`` used by the JARVIS baseline pipeline, so
these numbers are methodologically comparable with the E6 baseline table.
Canonical R keeps its own block-wise definition from e7_polymorph.py.

Chemistry-aware SOAP needs a species set covering both members of a pair; the
``prepare_path`` hook provided by the baseline API is called for every pair.

Two things this script measures rather than assumes
---------------------------------------------------
1. **Ranking** (average precision) on the near-duplicate task.
2. **Whether the descriptor is a crystal distance at all**: the distance from a
   crystal to a supercell of *itself*, which must be zero. Ranking alone is
   misleading, because a descriptor that responds to cell size can score well by
   separating polymorphs that merely differ in cell size. For the audit the
   Coulomb matrices are rebuilt with a padding large enough to hold the
   supercells; at the default padding of 20 they cannot represent them at all.

Reproducibility: the family selection and every perturbation seed are reproduced
exactly from e7_polymorph.py, so the pairs are the same ones. Canonical R is
recomputed here as a built-in check; its average precision must match the
original run.

Outputs: figures/e7_baselines.json
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
from pymatgen.core import Structure
from pymatgen.analysis.structure_matcher import StructureMatcher

import e1_supercell_safety as e1
import e7_polymorph as e7

warnings.filterwarnings("ignore")

_HERE = Path(__file__).parent
DEFAULT_FIGURES_DIR = _HERE / "figures"

# baseline key -> display label, in a sensible reporting order
BASELINES = {
    "R":                     "canonical R",
    "soap":                  "SOAP (full)",
    "soap_geo":              "SOAP (geometry only)",
    "soap_mu1nu1":           "SOAP (mu1nu1)",
    "soap_mu2":              "SOAP (mu2)",
    "soap_mu2_z":            "SOAP (mu2 + Z)",
    "soap_crossover":        "SOAP (crossover)",
    "coulomb_matrix":        "Coulomb matrix (eigenspectrum)",
    "coulomb_matrix_sorted": "Coulomb matrix (sorted L2)",
    "xrd_pattern":           "XRD pattern",
    "geometric_amd":         "geometric AMD",
    "random":                "random null (chance)",
}
XTALDIST_BASELINES = [k for k in BASELINES if k != "R"]

# padding large enough for the supercells used in the invariance audit
AUDIT_N_ATOMS_MAX = 200
INVARIANT_TOL = 1e-8


# ─────────────────────────────────────────────────────────────────────────────
# Descriptors
# ─────────────────────────────────────────────────────────────────────────────
def _rep(name: str, **kw):
    from xtaldist.baselines import get_baseline
    return get_baseline(name, **kw)


def baseline_distance(name: str, s_a: Structure, s_b: Structure,
                      **kw) -> float:
    """Euclidean distance between the two structures' ``total`` blocks."""
    rep = _rep(name, **kw)
    # chemistry-aware SOAP needs a species set spanning both members
    try:
        rep.prepare_path(s_a, s_b)
    except Exception:  # noqa: BLE001
        pass
    a = np.asarray(rep.blocks(s_a)["total"], float).ravel()
    b = np.asarray(rep.blocks(s_b)["total"], float).ravel()
    if a.shape != b.shape:
        return float("nan")
    return float(np.linalg.norm(a - b))


# ─────────────────────────────────────────────────────────────────────────────
# Per-family worker -- reproduces e7_polymorph's pairs exactly
# ─────────────────────────────────────────────────────────────────────────────
def worker(args) -> dict:
    group, k, k_lat, seed, screen = args
    rng = np.random.default_rng(seed)          # same seed as e7_polymorph.t1_worker
    out = {"pairs": [], "n_screened_out": 0, "error": None}
    try:
        s0 = e1.record_to_structure(group[0])
        d0 = e7.descriptor(s0, k, k_lat)       # canonical R blocks

        def score(s1, label):
            rec = {"label": label,
                   "n_sites_a": len(s0), "n_sites_b": len(s1),
                   "same_n": bool(len(s0) == len(s1))}
            rec["R"] = e7.pair_distances(d0, e7.descriptor(s1, k, k_lat))["d_R"]
            for name in XTALDIST_BASELINES:
                try:
                    rec[name] = baseline_distance(name, s0, s1)
                except Exception:  # noqa: BLE001
                    rec[name] = float("nan")
            out["pairs"].append(rec)

        # positive: the same material, perturbed (identical seed sequence)
        score(e7.perturb(s0, rng, e7.T1_STRAIN, e7.T1_SIGMA_POS), "positive")

        # negatives: genuinely different polymorphs of the same formula
        sm = StructureMatcher(primitive_cell=True, scale=False) if screen else None
        for g in group[1:3]:
            s1 = e1.record_to_structure(g)
            if sm is not None and sm.fit(s0, s1):
                out["n_screened_out"] += 1
                continue
            score(s1, "negative")
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Invariance audit: is each descriptor a crystal distance at all?
# ─────────────────────────────────────────────────────────────────────────────
def invariance_worker(args) -> dict:
    row, k, k_lat = args
    out = {"error": None, "variants": {}}
    try:
        s0 = e1.record_to_structure(row)
        d0 = e7.descriptor(s0, k, k_lat)
        for T in ([2, 1, 1], [2, 2, 2]):
            sc = s0.copy(); sc.make_supercell(T)
            key = "x".join(map(str, T))
            rec = {"R": e7.pair_distances(d0, e7.descriptor(sc, k, k_lat))["d_R"]}
            for name in XTALDIST_BASELINES:
                kw = ({"n_atoms_max": AUDIT_N_ATOMS_MAX}
                      if name.startswith("coulomb") else {})
                try:
                    rec[name] = baseline_distance(name, s0, sc, **kw)
                except Exception:  # noqa: BLE001
                    rec[name] = float("nan")
            out["variants"][key] = rec
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


# ─────────────────────────────────────────────────────────────────────────────
# main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="E7 T1 baselines from xtaldist.baselines")
    ap.add_argument("--parquet-dir", type=Path, default=e7.DEFAULT_PARQUET_DIR)
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--t1-formulas", type=int, default=1500)
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--k-lat", type=int, default=100)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--invariance", type=int, default=200,
                    help="structures for the supercell-invariance audit (0=skip)")
    ap.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    ap.add_argument("--tag", type=str, default="")
    args = ap.parse_args()
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"[E7-base] loading {args.splits} ...")
    records = e7.load_records(args.parquet_dir, args.splits)
    groups = e7.group_by_formula(records)
    multi2 = [g for g in groups.values() if len(g) >= 2]
    rng = np.random.default_rng(args.seed)      # same first draw as e7_polymorph
    idx = rng.choice(len(multi2), size=min(args.t1_formulas, len(multi2)),
                     replace=False)
    sel = [multi2[i] for i in idx]
    print(f"[E7-base] {len(records):,} structures, {len(multi2):,} formulas with "
          f">=2 polymorphs; using {len(sel)} ({time.time()-t0:.0f}s)")

    def run(fn, tasks, chunk=2):
        if args.n_jobs == 1:
            return [fn(t) for t in tasks]
        import multiprocessing as mp
        with mp.Pool(args.n_jobs) as pool:
            return pool.map(fn, tasks, chunksize=chunk)

    t = time.time()
    recs = run(worker, [(g, args.k, args.k_lat, args.seed + i, True)
                        for i, g in enumerate(sel)])
    print(f"[E7-base] scored in {time.time()-t:.0f}s")

    pairs = [p for r in recs for p in r["pairs"]]
    pos = [p for p in pairs if p["label"] == "positive"]
    neg = [p for p in pairs if p["label"] == "negative"]
    screened = sum(r["n_screened_out"] for r in recs)
    prevalence = len(pos) / max(len(pos) + len(neg), 1)

    metrics = {}
    for b in BASELINES:
        P = np.array([p[b] for p in pos], float)
        N = np.array([p[b] for p in neg], float)
        metrics[b] = e7.pr_curve(P[np.isfinite(P)], N[np.isfinite(N)])

    res = {
        "experiment": "E7_T1_baselines_from_xtaldist",
        "config": {
            "splits": args.splits, "t1_formulas": args.t1_formulas,
            "k": args.k, "k_lat": args.k_lat, "seed": args.seed,
            "baselines_source": "xtaldist.baselines",
            "distance": "Euclidean on the 'total' block (matches "
                        "compute_euclidean_distance_matrix in the JARVIS pipeline)",
            "perturbation": {"strain_max": e7.T1_STRAIN,
                             "sigma_pos": e7.T1_SIGMA_POS},
            "audit_n_atoms_max": AUDIT_N_ATOMS_MAX,
            "wall_time_s": round(time.time() - t0, 1),
        },
        "labels": BASELINES,
        "n_positives": len(pos), "n_negatives": len(neg),
        "n_negatives_screened_out": screened,
        "n_family_errors": sum(1 for r in recs if r["error"]),
        "positive_prevalence": prevalence,
        "metrics_all_pairs": metrics,
        "raw": {b: {"pos": [p[b] for p in pos], "neg": [p[b] for p in neg]}
                for b in BASELINES},
    }

    # ---- invariance audit ----
    if args.invariance > 0:
        t = time.time()
        sel_i = np.random.default_rng(args.seed + 5).choice(
            len(records), size=min(args.invariance, len(records)), replace=False)
        irecs = run(invariance_worker,
                    [(records[i], args.k, args.k_lat) for i in sel_i])
        iok = [r for r in irecs if not r["error"]]
        inv, worst = {}, {}
        for v in ("2x1x1", "2x2x2"):
            inv[v] = {}
            for b in BASELINES:
                a = np.array([r["variants"][v][b] for r in iok
                              if v in r["variants"]], float)
                a = a[np.isfinite(a)]
                inv[v][b] = {"median": float(np.median(a)) if a.size else None,
                             "max": float(np.max(a)) if a.size else None}
        for b in BASELINES:
            vals = [inv[v][b]["median"] for v in inv if inv[v][b]["median"] is not None]
            worst[b] = max(vals) if vals else None
        res["invariance_audit"] = {
            "n_structures": len(iok), "by_supercell": inv,
            "worst_case": worst,
            "is_supercell_invariant": {
                b: (worst[b] is not None and worst[b] < INVARIANT_TOL)
                for b in BASELINES},
            "note": "distance from a crystal to a supercell of itself; a crystal "
                    "distance must return 0. Worst of 2x1x1 and 2x2x2.",
            "wall_time_s": round(time.time() - t, 1),
        }

    out = args.figures_dir / f"e7_baselines{args.tag}.json"
    out.write_text(json.dumps(res, indent=2))

    # ---- console summary ----
    print(f"\n===== E7 T1 BASELINES (from xtaldist.baselines) =====")
    print(f"pairs: {len(pos)} positives / {len(neg)} negatives "
          f"({screened} screened out)   chance = {prevalence:.4f}\n")
    inv_ok = res.get("invariance_audit", {}).get("is_supercell_invariant", {})
    wc = res.get("invariance_audit", {}).get("worst_case", {})
    print(f"{'baseline':32s} {'AP':>7s} {'best F1':>8s} {'supercell err':>14s}  metric?")
    for b in sorted(BASELINES, key=lambda x: -metrics[x]["average_precision"]):
        w = wc.get(b)
        ws = f"{w:.2e}" if w is not None else "--"
        ok = inv_ok.get(b)
        tag = "" if ok is None else ("yes" if ok else "NO")
        print(f"{BASELINES[b]:32s} {metrics[b]['average_precision']:7.4f} "
              f"{metrics[b]['best_f1']:8.4f} {ws:>14s}  {tag}")
    print(f"\n[E7-base] wrote {out}")


if __name__ == "__main__":
    main()

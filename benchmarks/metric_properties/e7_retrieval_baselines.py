"""E7 supplement -- perturbed-query retrieval under classical baselines.

The published T3 result (e7_polymorph.json) ranks perturbed queries under R
only.  This script replays the identical rng draw sequence (T1 over multi2,
T2 over multi3, T3 db index over records, then the query subset), rebuilds
the same 100k-structure Alex-MP-20 database and 300 perturbed queries, and
scores retrieval under four descriptors:

  R            mean of per-block L_inf over the four R blocks (reproduces the
               published numbers; used as a sanity check)
  amd_shape    mean of per-block L_inf over the geometric blocks only
               (geo_shape + lat_shape sub-slices of the R vector)
  amd_eucl     Euclidean on the geometric-AMD baseline rep (k = k)
  xrd          L_inf on the 40-dim dhkl signature (same convention as T1)
  coulomb      Euclidean on the Coulomb eigenspectrum (n_atoms_max = 200)

SOAP is omitted from retrieval: featurising a 100k database under the full
SOAP rep is prohibitive; it is still covered in the T1 baseline scan and in
the E_hull correlation scan (e7_ehull_baselines.py).

Outputs: figures/e7_retrieval_baselines.json

Usage (SLURM, ~45 min on 128 cores):
  python e7_retrieval_baselines.py --n-jobs 128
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

warnings.filterwarnings("ignore")

_HERE = Path(__file__).parent
DEFAULT_FIGURES_DIR = _HERE / "figures"
COULOMB_NMAX = 200

_REPS: dict = {}


def _reps():
    """Per-process lazily constructed baseline reps (mp.Pool safe)."""
    if not _REPS:
        from xtaldist.baselines import get_baseline
        _REPS["amd"] = get_baseline("geometric_amd", k=100)
        _REPS["ce"] = get_baseline("coulomb_matrix", n_atoms_max=COULOMB_NMAX)
    return _REPS


def db_worker(args):
    row, k, k_lat = args
    try:
        s = e1.record_to_structure(row)
        d = e7.descriptor(s, k, k_lat)
        reps = _reps()
        return {
            "r": np.concatenate([d[b] for b in e7.R_BLOCKS]).astype(np.float32),
            "dhkl": np.asarray(d["dhkl"], np.float32),
            "amd": np.asarray(reps["amd"].blocks(s)["total"],
                              np.float32).ravel(),
            "ce": np.asarray(reps["ce"].blocks(s)["total"],
                             np.float32).ravel(),
        }
    except Exception:  # noqa: BLE001
        return None


def query_worker(args):
    row, k, k_lat, seed, levels = args
    rng = np.random.default_rng(seed)
    try:
        s0 = e1.record_to_structure(row)
        reps = _reps()
        out = {}
        for (slat, spos) in levels:
            sp = e7.perturb(s0, rng, slat, spos) if (slat or spos) else s0
            d = e7.descriptor(sp, k, k_lat)
            out[f"{slat}|{spos}"] = {
                "r": np.concatenate(
                    [d[b] for b in e7.R_BLOCKS]).astype(np.float32),
                "dhkl": np.asarray(d["dhkl"], np.float32),
                "amd": np.asarray(reps["amd"].blocks(sp)["total"],
                                  np.float32).ravel(),
                "ce": np.asarray(reps["ce"].blocks(sp)["total"],
                                 np.float32).ravel(),
            }
        return out
    except Exception:  # noqa: BLE001
        return None


def _eucl_rank(DB: np.ndarray, q: np.ndarray, chunk: int = 20000):
    n = DB.shape[0]
    dist = np.empty(n, dtype=np.float32)
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        dist[a:b] = np.linalg.norm(DB[a:b] - q[None, :], axis=1)
    return dist


def main():
    ap = argparse.ArgumentParser(
        description="E7 T3 baselines: perturbed-query retrieval")
    ap.add_argument("--parquet-dir", type=Path,
                    default=e7.DEFAULT_PARQUET_DIR)
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--k-lat", type=int, default=100)
    ap.add_argument("--t1-formulas", type=int, default=1500)
    ap.add_argument("--t2-formulas", type=int, default=4000)
    ap.add_argument("--t3-db", type=int, default=100000)
    ap.add_argument("--t3-queries", type=int, default=300)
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

    rng = np.random.default_rng(args.seed)
    rng.choice(len(multi2), size=min(args.t1_formulas, len(multi2)),
               replace=False)                                  # T1 draw
    rng.choice(len(multi3), size=min(args.t2_formulas, len(multi3)),
               replace=False)                                  # T2 draw
    idx = rng.choice(len(records),
                     size=min(args.t3_db, len(records)), replace=False)
    db_rows = [records[i] for i in idx]
    print(f"[E7-T3B] db={len(db_rows):,} queries={args.t3_queries}")

    def run_pool(fn, tasks, chunksize=1):
        if args.n_jobs == 1:
            return [fn(t) for t in tasks]
        import multiprocessing as mp
        with mp.Pool(args.n_jobs) as pool:
            return pool.map(fn, tasks, chunksize=chunksize)

    t0 = time.time()
    vecs = run_pool(db_worker, [(r, args.k, args.k_lat) for r in db_rows],
                    chunksize=8)
    keep = [i for i, v in enumerate(vecs) if v is not None]
    if len(keep) != len(vecs):
        print(f"[E7-T3B] {len(vecs)-len(keep)} db rows failed featurisation")
    DB = {key: np.stack([vecs[i][key] for i in keep])
          for key in ("r", "dhkl", "amd", "ce")}
    db_rows = [db_rows[i] for i in keep]      # filtered, as in e7_polymorph
    qsel = rng.choice(len(db_rows),
                      size=min(args.t3_queries, len(db_rows)), replace=False)
    print(f"[E7-T3B] database ready "
          f"({[(k, v.shape) for k, v in DB.items()]}, {time.time()-t0:.0f}s)")

    qres = run_pool(query_worker,
                    [(db_rows[i], args.k, args.k_lat,
                      args.seed + 9000 + j, e7.T3_LEVELS)
                     for j, i in enumerate(qsel)], chunksize=2)

    slices_r = e7.block_slices(args.k, args.k_lat)
    slices_geo = [slices_r[0], slices_r[2]]     # geo_shape + lat_shape
    metrics = {
        "R": lambda q, i: e7.rank_query(DB["r"], q["r"], slices_r),
        "amd_shape": lambda q, i: e7.rank_query(DB["r"], q["r"], slices_geo),
        "amd_eucl": lambda q, i: _eucl_rank(DB["amd"], q["amd"]),
        "xrd": lambda q, i: np.abs(DB["dhkl"] - q["dhkl"][None, :]).max(axis=1),
        "coulomb": lambda q, i: _eucl_rank(DB["ce"], q["ce"]),
    }

    per_level = {}
    for (slat, spos) in e7.T3_LEVELS:
        key = f"{slat}|{spos}"
        entry = {"sigma_lat": slat, "sigma_pos": spos}
        for mname, dist_fn in metrics.items():
            ranks = []
            for j, qp in enumerate(qsel):
                if j >= len(qres) or qres[j] is None or key not in qres[j]:
                    continue
                d = dist_fn(qres[j][key], qp)
                ranks.append(int(np.sum(d < d[qp]) + 1))
            ranks = np.array(ranks, float)
            entry[mname] = {
                "n_queries": int(ranks.size),
                "MRR": float(np.mean(1.0 / ranks)) if ranks.size else None,
                "top1": float(np.mean(ranks <= 1)) if ranks.size else None,
                "top10": float(np.mean(ranks <= 10)) if ranks.size else None,
                "median_rank": float(np.median(ranks)) if ranks.size else None,
            }
        per_level[key] = entry
        print(f"  lat={slat} pos={spos} "
              + "  ".join(f"{m}={entry[m]['top1']:.3f}" for m in metrics))

    results = {
        "experiment": "E7_T3_retrieval_baselines",
        "config": {"parquet_dir": str(args.parquet_dir), "splits": args.splits,
                   "k": args.k, "k_lat": args.k_lat, "seed": args.seed,
                   "t3_db": args.t3_db, "t3_queries": args.t3_queries,
                   "levels": e7.T3_LEVELS, "coulomb_n_atoms_max": COULOMB_NMAX,
                   "metrics": {"R": "mean per-block L_inf over 4 R blocks",
                               "amd_shape": "mean L_inf over geo_shape + "
                                            "lat_shape blocks",
                               "amd_eucl": "Euclidean on geometric AMD rep "
                                           "(k=100)",
                               "xrd": "L_inf on 40-dim dhkl signature",
                               "coulomb": "Euclidean on Coulomb eigenspectrum "
                                          "(n_atoms_max=200)"}},
        "db_size": int(DB["r"].shape[0]),
        "per_level": per_level,
        "wall_time_s": round(time.time() - t_start, 1),
    }
    out = args.figures_dir / f"e7_retrieval_baselines{args.tag}.json"
    with open(out, "w") as fh:
        json.dump(results, fh, indent=1)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()

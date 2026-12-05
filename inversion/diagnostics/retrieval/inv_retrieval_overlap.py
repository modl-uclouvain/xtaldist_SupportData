"""I-j retrieval baseline and I-k train/test overlap for the inversion (COMPUTE_PLAN_20261121.md).

Features: the R_ext vector of the v20261117 k=200 caches (1,439 dims, the decoder's input),
z-scored per dimension with training mean/std, Euclidean distance. Cache row i = row i of the
Alex-MP-20 parquet after the >= 2-atom filter (checked through the atom count).
StructureMatcher: primitive_cell=True, scale=False, attempt_supercell=True (sm_fixed of
eval_pipeline_pruned.py), plus scale=True.

I-j  For the evaluation sets (strat 950, rand 1000), the nearest training structure in R_ext is
     returned as the "decoded" answer. Reported: atom count, space group, Wyckoff histogram (with
     SG), composition and StructureMatcher match with the query, overall and by N.
I-k  For every test row: does a training structure with the same reduced formula match it under
     StructureMatcher? Candidates: the 5 nearest same-formula training structures in R_ext.
     Reported overall, by N, and per row (npy) to stratify the reconstruction results.

Run (orb_env, CPU):  python inv_retrieval_overlap.py --n-jobs 32
--k50 (2026-11-27): I-j only, on the k=50 caches used by the final decoder (187 dims) -> retrieval_baseline_k50.json.
Outputs (this directory): retrieval_baseline.json, train_test_overlap.json, test_overlap_flags.npy
"""
from __future__ import annotations

import argparse
import collections
import json
import time
from math import gcd
from functools import reduce
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
INV = HERE.parents[1]
C = INV / "cache"
CACHE = {s: C / f"{s}_full_mattervial_pca_d40_k200_klat200_compmattervial_v20261117_cache.h5"
         for s in ("train", "test")}
PARQ = {s: INV / "data" / "alex_mp_20" / f"{s}.parquet" for s in ("train", "test")}
SETS = {"strat": INV / "eval_sets" / "test_strat_n50_seed0_sorted.npy",
        "rand": INV / "eval_sets" / "test_rand1000_seed1.npy"}


def load_split(s):
    df = pd.read_parquet(PARQ[s], columns=["positions", "cell", "atomic_numbers", "material_id"])
    df = df[df["atomic_numbers"].apply(len) >= 2].reset_index(drop=True)
    with h5py.File(CACHE[s], "r") as f:
        X = f["r_vector"][:].astype(np.float32)
        meta = {k: f[k][:] for k in ("count", "sg", "wyckoff_hist", "composition_histogram")}
    if not (meta["count"] == df["atomic_numbers"].apply(len).values).all():
        raise RuntimeError(f"{s}: cache rows do not follow the filtered parquet")
    return df, X, meta


def reduced_formula(z):
    c = collections.Counter(int(x) for x in z)
    g = reduce(gcd, c.values())
    return tuple(sorted((k, v // g) for k, v in c.items()))


def structure(r):
    from pymatgen.core import Structure
    return Structure(np.vstack(r["cell"]).astype(np.float64), [int(z) for z in r["atomic_numbers"]],
                     np.vstack(r["positions"]).astype(np.float64), coords_are_cartesian=True)


def sm_pair(a, b):
    from pymatgen.analysis.structure_matcher import StructureMatcher
    try:
        f = StructureMatcher(primitive_cell=True, scale=False, attempt_supercell=True).fit(a, b)
        s = StructureMatcher(primitive_cell=True, scale=True, attempt_supercell=True).fit(a, b)
        return bool(f), bool(s)
    except Exception:
        return False, False


def sm_any(q, cands):
    for c in cands:
        if sm_pair(q, c)[0]:
            return True
    return False


def nn_global(Q, X, chunk=256):
    xx = (X ** 2).sum(1)
    out_i, out_d = np.empty(len(Q), int), np.empty(len(Q))
    for a in range(0, len(Q), chunk):
        q = Q[a:a + chunk]
        d = (q ** 2).sum(1)[:, None] + xx[None] - 2 * q @ X.T
        out_i[a:a + chunk] = d.argmin(1)
        out_d[a:a + chunk] = np.sqrt(np.maximum(d.min(1), 0))
    return out_i, out_d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=32)
    ap.add_argument("--k50", action="store_true", help="I-j only, k=50 caches of the final decoder")
    args = ap.parse_args()
    if args.k50:
        CACHE.update({s: INV / "common" / "cache" / f"{s}_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5" for s in ("train", "test")})
    for fn in (("retrieval_baseline_k50.json",) if args.k50 else ("retrieval_baseline.json", "train_test_overlap.json", "test_overlap_flags.npy")):
        if (HERE / fn).exists():
            raise FileExistsError(HERE / fn)
    t0 = time.time()
    dtr, Xtr, mtr = load_split("train")
    dte, Xte, mte = load_split("test")
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1.0
    Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
    del Xtr, Xte
    print(f"[load] train {Ztr.shape}, test {Zte.shape} ({time.time()-t0:.0f}s)", flush=True)

    # ---- I-j retrieval baseline ---------------------------------------------------------------
    ret = {"features": ("R_ext k=50 (NMF-30 composition) r_vector" if args.k50 else "R_ext k=200 v20261117 r_vector")
           + ", train z-score, Euclidean", "sets": {}}
    for name, path in SETS.items():
        rows = np.load(path)
        idx, dist = nn_global(Zte[rows], Ztr)
        sm = Parallel(n_jobs=args.n_jobs)(delayed(sm_pair)(structure(dte.iloc[r]), structure(dtr.iloc[j]))
                                          for r, j in zip(rows, idx))
        recs = []
        for k, (r, j) in enumerate(zip(rows, idx)):
            recs.append({"row": int(r), "train_row": int(j), "dist": float(dist[k]),
                         "n": int(mte["count"][r]),
                         "count_match": bool(mte["count"][r] == mtr["count"][j]),
                         "sg_match": bool(mte["sg"][r] == mtr["sg"][j]),
                         "wyckoff_match": bool(mte["sg"][r] == mtr["sg"][j] and np.array_equal(
                             np.rint(mte["wyckoff_hist"][r]), np.rint(mtr["wyckoff_hist"][j]))),
                         "composition_match": bool(np.array_equal(
                             np.rint(mte["composition_histogram"][r]), np.rint(mtr["composition_histogram"][j]))),
                         "sm_match": sm[k][0], "sm_match_scaled": sm[k][1]})
        keys = ["count_match", "sg_match", "wyckoff_match", "composition_match", "sm_match", "sm_match_scaled"]
        by_n = collections.defaultdict(list)
        for rr in recs:
            by_n[rr["n"]].append(rr)
        ret["sets"][name] = {
            "n": len(recs), "overall": {k: float(np.mean([rr[k] for rr in recs])) for k in keys},
            "by_n": {n: {"count": len(v), **{k: float(np.mean([rr[k] for rr in v])) for k in keys}}
                     for n, v in sorted(by_n.items())},
            "records": recs}
        print(f"[I-j] {name}: {ret['sets'][name]['overall']} ({time.time()-t0:.0f}s)", flush=True)
    (HERE / ("retrieval_baseline_k50.json" if args.k50 else "retrieval_baseline.json")).write_text(json.dumps(ret, indent=1))
    if args.k50:
        return

    # ---- I-k train/test overlap ---------------------------------------------------------------
    groups = collections.defaultdict(list)
    for j, z in enumerate(dtr["atomic_numbers"]):
        groups[reduced_formula(z)].append(j)
    jobs = []
    for r, z in enumerate(dte["atomic_numbers"]):
        cand = groups.get(reduced_formula(z), [])
        if not cand:
            jobs.append((r, []))
            continue
        cand = np.asarray(cand)
        d = ((Ztr[cand] - Zte[r]) ** 2).sum(1)
        jobs.append((r, cand[np.argsort(d)[:5]].tolist()))
    print(f"[I-k] candidates built ({time.time()-t0:.0f}s); rows with same-formula train: "
          f"{sum(bool(c) for _, c in jobs)}/{len(jobs)}", flush=True)
    flags = Parallel(n_jobs=args.n_jobs, batch_size=64)(
        delayed(sm_any)(structure(dte.iloc[r]), [structure(dtr.iloc[j]) for j in c]) if c else delayed(bool)(False)
        for r, c in jobs)
    flags = np.asarray(flags, bool)
    np.save(HERE / "test_overlap_flags.npy", flags)
    n = mte["count"]
    ov = {"n_test": int(len(flags)), "frac_with_same_formula_train": float(np.mean([bool(c) for _, c in jobs])),
          "frac_duplicate_in_train": float(flags.mean()),
          "by_n": {int(k): float(flags[n == k].mean()) for k in np.unique(n)},
          "subsets": {name: float(flags[np.load(p)].mean()) for name, p in SETS.items()}}
    (HERE / "train_test_overlap.json").write_text(json.dumps(ov, indent=1))
    print(f"[I-k] {json.dumps({k: v for k, v in ov.items() if k != 'by_n'})} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()

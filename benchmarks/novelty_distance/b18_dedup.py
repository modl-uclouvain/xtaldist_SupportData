"""P2 (COMPUTE_PLAN_20261121.md): R as a StructureMatcher pre-filter, deduplication of Alex-MP-20.

Structures: Alex-MP-20 train + val + test parquets (xtaldist_inv/data/alex_mp_20), all rows.
Formulation: F0 (R: k=50, lambda=0.5, early fusion, MatterVial-832, lc, Gaussian, L-inf).

Stage "featurize --split S --chunk i": F0 vectors of rows [i*CHUNK, (i+1)*CHUNK) of split S ->
  data/n18_dedup/F0/<S>_<i>.npz (rows, ok, reduced formula). Resumable per chunk.
Stage "analyze":
  1. group all structures by reduced formula; within each group, pairs with F0 distance < t for
     t in T_GRID (pairs counted once);
  2. StructureMatcher (pymatgen defaults) on every candidate pair with distance < T_CONFIRM;
     duplicate groups = connected components of confirmed pairs;
  3. audit: AUDIT_GROUPS formula groups with 2..AUDIT_MAX members, sampled uniformly over groups
     (seed 0); StructureMatcher on all pairs = ground truth; recall and precision of "distance < t"
     per threshold, and wall time of brute force vs pre-filter, extrapolated to all groups.
  -> data/n18_dedup.json
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from ndutils.paths import ALEX_MP20_DIR, DATA_DIR  # noqa: E402

OUT = DATA_DIR / "n18_dedup"
CHUNK = 20000
SPLITS = ["train", "val", "test"]
T_GRID = [0.02, 0.04, 0.06, 0.08]
T_CONFIRM = 0.08
AUDIT_GROUPS = 400
AUDIT_MAX = 40
MAX_CONFIRM = 300000  # StructureMatcher on a uniform sample of the candidates if there are more


def load_rows(split):
    return pd.read_parquet(ALEX_MP20_DIR / f"{split}.parquet",
                           columns=["positions", "cell", "atomic_numbers", "material_id"])


def to_structure(r):
    from pymatgen.core import Structure
    return Structure(np.vstack(r["cell"]).astype(np.float64), [int(z) for z in r["atomic_numbers"]],
                     np.vstack(r["positions"]).astype(np.float64), coords_are_cartesian=True)


def featurize(split, chunk, n_jobs):
    from joblib import Parallel, delayed
    from b13_pilot import featurize as f0
    from ndutils.rfeatures import load_static_embeddings
    fp = OUT / "F0" / f"{split}_{chunk:03d}.npz"
    if fp.exists():
        print(f"exists {fp}")
        return
    df = load_rows(split).iloc[chunk * CHUNK:(chunk + 1) * CHUNK]
    if len(df) == 0:
        print("empty chunk")
        return
    S = Parallel(n_jobs=n_jobs)(delayed(to_structure)(r) for r in df.to_dict("records"))
    t0 = time.time()
    X = f0(S, load_static_embeddings(), n_jobs)
    formula = [s.composition.reduced_formula for s in S]
    fp.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(fp, rows=X, ok=np.isfinite(X).all(1), formula=np.array(formula),
                        material_id=df["material_id"].astype(str).to_numpy(),
                        start=chunk * CHUNK)
    print(f"[{split} {chunk}] {len(S)} structures, {np.isfinite(X).all(1).sum()} ok, "
          f"{time.time()-t0:.0f}s featurisation", flush=True)


def sm_fit(a, b):
    from pymatgen.analysis.structure_matcher import StructureMatcher
    try:
        return bool(StructureMatcher().fit(a, b))
    except Exception:
        return False


def analyze(n_jobs, form="F0"):
    """form: F0, or a block-weighted variant of the stored F0 vectors (b15_formulations.py):
    F6 R_stab, F7 R_w, F10 R_crys (crystal blocks only)."""
    from joblib import Parallel, delayed
    import b15_formulations as b15
    W = {"F0": None, "F6": b15.W_STAB, "F7": b15.W_W, "F10": b15.W_CRYS}[form]
    fp = DATA_DIR / f"n18_dedup_{form}_auc.json"  # n18_dedup.json: first F0 run (no audit AUC)
    if fp.exists():
        raise FileExistsError(fp)
    t0 = time.time()
    X, ok, formula, key = [], [], [], []
    for split in SPLITS:
        n = len(load_rows(split))
        for c in range((n + CHUNK - 1) // CHUNK):
            d = np.load(OUT / "F0" / f"{split}_{c:03d}.npz")
            X.append(d["rows"]); ok.append(d["ok"]); formula += d["formula"].tolist()
            key += [(split, int(d["start"]) + i) for i in range(len(d["ok"]))]
    X, ok = np.vstack(X), np.concatenate(ok)
    if W is not None:
        X = X * W
    print(f"[load] {len(X)} structures, {ok.sum()} ok ({time.time()-t0:.0f}s)", flush=True)
    groups = collections.defaultdict(list)
    for i, f in enumerate(formula):
        if ok[i]:
            groups[f].append(i)
    sizes = np.array([len(v) for v in groups.values()])
    # 1. candidate pairs within formula groups
    cand = {t: 0 for t in T_GRID}
    pairs_confirm = []
    n_pairs_total = 0
    for f, idx in groups.items():
        if len(idx) < 2:
            continue
        idx = np.asarray(idx)
        n_pairs_total += len(idx) * (len(idx) - 1) // 2
        for a in range(0, len(idx), 64):
            D = np.abs(X[idx[a:a + 64], None, :] - X[None, idx, :]).max(-1)
            ii, jj = np.nonzero(D < T_CONFIRM)
            for i_, j_ in zip(ii, jj):
                gi, gj = a + i_, j_
                if gi < gj:
                    d = D[i_, j_]
                    pairs_confirm.append((int(idx[gi]), int(idx[gj]), float(d)))
                    for t in T_GRID:
                        cand[t] += d < t
    print(f"[pairs] {n_pairs_total} same-formula pairs; candidates below {T_CONFIRM}: {len(pairs_confirm)} "
          f"({time.time()-t0:.0f}s)", flush=True)
    # structures needed for StructureMatcher
    dfs = {s: load_rows(s) for s in SPLITS}

    def struct(i):
        s, r = key[i]
        return to_structure(dfs[s].iloc[r])

    sampled = len(pairs_confirm) > MAX_CONFIRM
    if sampled:
        sel = np.random.default_rng(1).choice(len(pairs_confirm), MAX_CONFIRM, replace=False)
        pairs_confirm = [pairs_confirm[k] for k in np.sort(sel)]
    t1 = time.time()
    conf = Parallel(n_jobs=n_jobs, batch_size=64)(delayed(sm_fit)(struct(i), struct(j)) for i, j, _ in pairs_confirm)
    t_prefilter_sm = time.time() - t1
    confirmed = [(i, j, d) for (i, j, d), c in zip(pairs_confirm, conf) if c]
    # connected components of confirmed pairs
    parent = {}

    def find(x):
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x
    for i, j, _ in confirmed:
        a, b = find(i), find(j)
        if a != b:
            parent[a] = b
    comp = collections.Counter(find(i) for i, j, _ in confirmed for i in (i, j))
    in_dup = set(x for i, j, _ in confirmed for x in (i, j))
    n_struct = int(ok.sum())
    n_removed = len(in_dup) - len(set(find(x) for x in in_dup))
    out = {"formulation": form, "n_structures": n_struct, "n_formula_groups": int(len(groups)),
           "group_size_max": int(sizes.max()), "n_same_formula_pairs": int(n_pairs_total),
           "candidates_below_t": {str(t): int(v) for t, v in cand.items()},
           "n_candidates_confirm": len(pairs_confirm), "confirm_sampled": bool(sampled), "n_confirmed_duplicate_pairs": len(confirmed),
           "confirmed_frac_by_t": {str(t): float(np.mean([c for (i, j, d), c in zip(pairs_confirm, conf) if d < t]))
                                   if any(d < t for _, _, d in pairs_confirm) else None for t in T_GRID},
           "n_structures_in_duplicate_groups": len(in_dup),
           "n_duplicate_groups": len(set(find(x) for x in in_dup)),
           "largest_duplicate_group": int(max(comp.values())) if comp else 0,
           "n_after_dedup": n_struct - n_removed, "frac_removed": n_removed / n_struct,
           "time_prefilter_sm_s": t_prefilter_sm}
    print(json.dumps(out), flush=True)
    # 3. audit with brute-force StructureMatcher
    rng = np.random.default_rng(0)
    eligible = [f for f, v in groups.items() if 2 <= len(v) <= AUDIT_MAX]
    pick = rng.choice(len(eligible), size=min(AUDIT_GROUPS, len(eligible)), replace=False)
    audit_pairs = []
    for g in pick:
        idx = groups[eligible[g]]
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                audit_pairs.append((idx[a], idx[b], float(np.abs(X[idx[a]] - X[idx[b]]).max())))
    t2 = time.time()
    truth = np.asarray(Parallel(n_jobs=n_jobs, batch_size=64)(
        delayed(sm_fit)(struct(i), struct(j)) for i, j, _ in audit_pairs), bool)
    t_audit = time.time() - t2
    d = np.array([p[2] for p in audit_pairs])
    audit = {"n_groups": int(len(pick)), "n_pairs": int(len(audit_pairs)), "n_true_duplicates": int(truth.sum()),
             "sm_seconds_per_pair_wall": t_audit / max(len(audit_pairs), 1) * n_jobs,
             "auc": float(__import__("sklearn.metrics", fromlist=["roc_auc_score"]).roc_auc_score(truth, -d))
             if 0 < truth.sum() < len(truth) else None,
             "by_t": {str(t): {"recall": float((d[truth] < t).mean()) if truth.any() else None,
                               "precision": float(truth[d < t].mean()) if (d < t).any() else None,
                               "frac_pairs_flagged": float((d < t).mean())} for t in T_GRID}}
    sec = audit["sm_seconds_per_pair_wall"]
    audit["extrapolated_cpu_hours_bruteforce_all_groups"] = sec * n_pairs_total / 3600
    audit["extrapolated_cpu_hours_prefilter"] = sec * len(pairs_confirm) / 3600
    out["audit"] = audit
    print(json.dumps(audit), flush=True)
    fp.write_text(json.dumps(out, indent=1))
    print(f"wrote {fp} ({time.time()-t0:.0f}s)")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="stage", required=True)
    f = sub.add_parser("featurize")
    f.add_argument("--split", required=True, choices=SPLITS)
    f.add_argument("--chunk", type=int, required=True)
    f.add_argument("--n-jobs", type=int, default=32)
    a = sub.add_parser("analyze")
    a.add_argument("--n-jobs", type=int, default=32)
    a.add_argument("--form", default="F0", choices=["F0", "F6", "F7", "F10"])
    sub.add_parser("nchunks")
    args = ap.parse_args()
    if args.stage == "featurize":
        featurize(args.split, args.chunk, args.n_jobs)
    elif args.stage == "nchunks":
        for s in SPLITS:
            print(s, (len(load_rows(s)) + CHUNK - 1) // CHUNK)
    else:
        analyze(args.n_jobs, args.form)


if __name__ == "__main__":
    main()

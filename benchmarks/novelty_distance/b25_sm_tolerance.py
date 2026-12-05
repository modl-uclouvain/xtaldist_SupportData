"""N25 (T5): sensitivity of the copy-detection table to the StructureMatcher tolerances.

The exhaustive copy labels of N21 (b21_copy_exhaustive.py) use pymatgen's default StructureMatcher tolerances
(ltol = 0.2, stol = 0.3, angle_tol = 5). Here every one of the 17,392 (query, same-formula training structure)
pairs is relabelled with
  strict   ltol = 0.1, stol = 0.15, angle_tol = 3
  loose    ltol = 0.3, stol = 0.5,  angle_tol = 10
  default  ltol = 0.2, stol = 0.3,  angle_tol = 5   (control: must reproduce data/n21/labels.pkl)
and the copy-detection AUC table is recomputed for R, AMD, PDD, GNN, MACE and ecumetric (ECU) from the
per-structure distances already stored in data/n21_copy_exhaustive_scores.parquet (the distances do not depend
on the labels). The rows of that parquet follow the insertion order of data/n21/labels.pkl grouped by set
(b21 stage_analyse); the alignment is checked against the stored copy and has_formula columns.

Stages:
  labels   python b25_sm_tolerance.py labels --tol strict --n-jobs 32   -> data/n25/labels_strict.pkl
  analyse  python b25_sm_tolerance.py analyse                           -> data/n25_sm_tolerance.json
--limit N: first N queries per set (tests; outputs carry a _limitN suffix).
"""
from __future__ import annotations

import argparse
import collections
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from b21_copy_exhaustive import SETS, queries  # noqa: E402
from ndutils.paths import DATA_DIR  # noqa: E402

TOLS = {"strict": dict(ltol=0.1, stol=0.15, angle_tol=3),
        "default": dict(ltol=0.2, stol=0.3, angle_tol=5),
        "loose": dict(ltol=0.3, stol=0.5, angle_tol=10)}
DETS = ("R", "AMD", "PDD", "GNN", "MACE", "ECU")
OUT = DATA_DIR / "n25"


def sm_all(q, cands, tol):
    from pymatgen.analysis.structure_matcher import StructureMatcher
    sm = StructureMatcher(**tol)
    hit, err = [], 0
    for j, c in cands:
        try:
            if sm.fit(q, c):
                hit.append(j)
        except Exception:
            err += 1
    return hit, err


def stage_labels(args):
    from joblib import Parallel, delayed
    from ndutils.structures import load_mp20
    t0 = time.time()
    Q = queries(args.limit)
    train = load_mp20("train", seed=0)[0]
    todo = [(s, i, q, c) for s, i, q, c in Q if c]
    todo.sort(key=lambda x: -len(x[2]) * len(x[3]))
    print(f"tol {args.tol} {TOLS[args.tol]}: queries {len(Q)}, with formula {len(todo)}, "
          f"pairs {sum(len(c) for *_, c in todo)}", flush=True)
    res = Parallel(n_jobs=args.n_jobs, batch_size=1)(
        delayed(sm_all)(q, [(j, train[j]) for j in c], TOLS[args.tol]) for _, _, q, c in todo)
    lab = {(s, i): {"cands": c, "match": [], "err": 0} for s, i, _, c in Q}
    for (s, i, _, c), (hit, err) in zip(todo, res):
        lab[(s, i)].update(match=hit, err=err)
    OUT.mkdir(exist_ok=True)
    fp = OUT / f"labels_{args.tol}{'_limit%d' % args.limit if args.limit else ''}.pkl"
    pickle.dump(lab, open(fp, "wb"))
    print(f"copies {sum(bool(v['match']) for v in lab.values())} / {len(lab)}, matched pairs "
          f"{sum(len(v['match']) for v in lab.values())}, SM errors {sum(v['err'] for v in lab.values())} "
          f"({time.time()-t0:.0f}s) -> {fp}", flush=True)


def rec90(yy, ss):
    o = np.argsort(-ss, kind="stable")
    tp = np.cumsum(yy[o])
    ok = np.flatnonzero(tp / np.arange(1, len(o) + 1) >= 0.9)
    return tp[ok[-1]] / yy.sum() if len(ok) else 0.0


def stage_analyse(args):
    from sklearn.metrics import roc_auc_score
    sfx = f"_limit{args.limit}" if args.limit else ""
    ref = pickle.load(open(DATA_DIR / "n21" / "labels.pkl", "rb"))
    keys = [(s, i) for s in SETS for (ss, i) in ref if ss == s]  # row order of the N21 scores parquet
    d = pd.read_parquet(DATA_DIR / "n21_copy_exhaustive_scores.parquet")
    if len(d) != len(keys) or not (d["set"].to_numpy() == np.array([k[0] for k in keys])).all() \
            or not (d["copy"].to_numpy() == np.array([bool(ref[k]["match"]) for k in keys])).all() \
            or not (d["has_formula"].to_numpy() == np.array([bool(ref[k]["cands"]) for k in keys])).all():
        raise ValueError("scores parquet rows do not align with data/n21/labels.pkl")
    labs = {t: pickle.load(open(OUT / f"labels_{t}{sfx}.pkl", "rb")) for t in TOLS
            if (OUT / f"labels_{t}{sfx}.pkl").exists()}
    if args.limit:  # rows present in the limited label files
        sel = np.array([k in labs["default"] for k in keys])
        d, keys = d[sel].reset_index(drop=True), [k for k, s_ in zip(keys, sel) if s_]
    h = d["has_formula"].to_numpy()
    y21 = d["copy"].to_numpy()
    out = {"tolerances": {t: TOLS[t] for t in labs}, "n": len(d), "n_has_formula": int(h.sum()),
           "n21_copies": int(y21.sum()), "labels": {}, "auc": {}}
    big = 1e6
    sc = {t: -np.minimum(d[t].to_numpy(), big) for t in DETS}
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, int(h.sum()), int(h.sum())) for _ in range(args.n_boot)]
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    for t, lab in labs.items():
        y = np.array([bool(lab[k]["match"]) for k in keys])
        pairs = sum(len(lab[k]["match"]) for k in keys)
        out["labels"][t] = {"copies": int(y.sum()), "copies_filtered_fraction": float(y[h].mean()),
                            "matched_pairs": int(pairs), "sm_errors": int(sum(lab[k]["err"] for k in keys)),
                            "gained_vs_n21": int((y & ~y21).sum()), "lost_vs_n21": int((~y & y21).sum()),
                            "copies_without_formula": int((y & ~h).sum()),
                            "per_set_copies": {s: int(y[d["set"].to_numpy() == s].sum()) for s in SETS}}
        yh = y[h]
        res = {"filter_only_auc_all": float(roc_auc_score(y, h.astype(float)))}
        bt = collections.defaultdict(list)
        for b in boots:
            for m in DETS:
                bt[m].append(roc_auc_score(yh[b], sc[m][h][b]))
        for m in DETS:
            res[m] = {"auc_all": float(roc_auc_score(y, sc[m])),
                      "auc_filtered": float(roc_auc_score(yh, sc[m][h])),
                      "auc_filtered_ci": ci(bt[m]),
                      "recall_at_prec90_filtered": float(rec90(yh, sc[m][h]))}
            if m != "R":
                res[m]["auc_diff_R_minus_ci"] = ci(np.subtract(bt["R"], bt[m]))
        res["ranking_filtered"] = sorted(DETS, key=lambda m: -res[m]["auc_filtered"])
        out["auc"][t] = res
        print(f"\n== {t} {TOLS[t]}: copies {y.sum()} (gained {out['labels'][t]['gained_vs_n21']}, "
              f"lost {out['labels'][t]['lost_vs_n21']}), filtered copy fraction {yh.mean():.3f}")
        for m in DETS:
            r = res[m]
            print(f"  {m:5s} AUC all {r['auc_all']:.3f}  filtered {r['auc_filtered']:.3f} "
                  f"[{r['auc_filtered_ci'][0]:.3f}, {r['auc_filtered_ci'][1]:.3f}]  rec@90 "
                  f"{r['recall_at_prec90_filtered']:.2f}" +
                  (f"  R-minus CI [{r['auc_diff_R_minus_ci'][0]:+.3f}, {r['auc_diff_R_minus_ci'][1]:+.3f}]"
                   if m != "R" else ""))
        print("  ranking:", " > ".join(res["ranking_filtered"]))
    fp = DATA_DIR / f"n25_sm_tolerance{sfx}.json"
    fp.write_text(json.dumps(out, indent=1))
    print("->", fp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["labels", "analyse"])
    ap.add_argument("--tol", choices=list(TOLS), default="default")
    ap.add_argument("--n-jobs", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    {"labels": stage_labels, "analyse": stage_analyse}[args.stage](args)


if __name__ == "__main__":
    main()

"""N13: nearest MP-20 training structure before vs after MACE-MP-0b3 relaxation.

For the relaxed subset (first 500 of test and of each generator, b13_energy.py) recomputes the R
(k=50, lambda=0.5, lc) top-5 nearest training structures of the relaxed structure and checks
StructureMatcher against them, so the copy status before (from b13_identity.py) and after
relaxation can be compared. Copy by R = a training structure with the same reduced formula among
the top 5 within R distance t.

Also records the R block that sets the nearest-training distance before and after relaxation.

Run (novelty_env):  python b13_relaxed_nn.py --n-jobs 32 [--out n13_relaxed_nn.json]
Output: data/<out>
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from b13_identity import F_TRAIN  # noqa: E402
from b13_pilot import featurize, sm_match, top5  # noqa: E402
from ndutils.paths import DATA_DIR  # noqa: E402
from ndutils.rfeatures import load_static_embeddings  # noqa: E402
from ndutils.structures import load_mp20  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=32)
    ap.add_argument("--out", default="n13_relaxed_nn.json", help="output name under data/")
    args = ap.parse_args()
    t0 = time.time()
    from pymatgen.core import Structure
    root = DATA_DIR / "n13_full"
    names = [n for n in json.loads((root / "sets" / "_names.json").read_text())
             if n == "test" or n.startswith("gen_")]
    train, _ = load_mp20("train", seed=0)
    train_formula = [s.composition.reduced_formula for s in train]
    F_train = np.load(F_TRAIN)
    ok_train = np.isfinite(F_train).all(1)
    ref_idx = np.flatnonzero(ok_train)
    F_ref = F_train[ok_train]
    emb = load_static_embeddings()
    out = {}
    for name in names:
        before = []
        for f in sorted((root / "A").glob(f"{name}_[0-9][0-9][0-9][0-9][0-9].json")):
            c = json.loads(f.read_text())
            for i in range(len(c["nn_dist"])):
                before.append({"nn_dist": c["nn_dist"][i], "nn_train_index": c["nn_train_index"][i],
                               "sm": c["sm_match_ranks"][i], "block": c["nn_block"][i]})
        rl = {}  # set index -> relaxation record (chunks may be missing while the GPU step runs)
        for f in sorted((root / "C").glob(f"{name}_relax_[0-9][0-9][0-9][0-9][0-9].pkl")):
            c = pickle.load(open(f, "rb"))
            for k, r in enumerate(c["results"]):
                rl[c["start"] + k] = r
        ok = sorted(i for i, r in rl.items() if "relaxed" in r)
        S = [Structure.from_dict(rl[i]["relaxed"]) for i in ok]
        F = featurize(S, emb, args.n_jobs)
        good = np.isfinite(F).all(1)
        d5 = np.full((len(S), 5), np.nan)
        i5 = np.full((len(S), 5), -1)
        blk = ["failed"] * len(S)
        if good.any():
            dd, ii, bb = top5(F[good], F_ref)
            d5[good], i5[good] = dd, ref_idx[ii]
            for j, b in zip(np.flatnonzero(good), bb):
                blk[j] = b
        sm = Parallel(n_jobs=args.n_jobs)(
            delayed(sm_match)(S[j], [train[t] for t in i5[j]]) if good[j] else delayed(list)()
            for j in range(len(S)))
        recs = []
        for j, i in enumerate(ok):
            f = S[j].composition.reduced_formula
            b = before[i]
            def same(idx, dist):
                return [float(x) for t, x in zip(idx, dist) if t >= 0 and train_formula[t] == f]
            recs.append({"i": i, "formula": f,
                         "before_nn": b["nn_dist"][0], "before_same_formula": same(b["nn_train_index"], b["nn_dist"]),
                         "before_sm": len(b["sm"]) > 0, "before_block": b["block"],
                         "after_block": blk[j],
                         "after_nn": float(d5[j, 0]), "after_same_formula": same(i5[j], d5[j]),
                         "after_sm": len(sm[j]) > 0})
        out[name] = recs
        bs = np.mean([r["before_sm"] for r in recs]); as_ = np.mean([r["after_sm"] for r in recs])
        print(f"[{name}] n={len(recs)} SM copy before {bs:.3f} after {as_:.3f}; median R nn before "
              f"{np.nanmedian([r['before_nn'] for r in recs]):.4f} after "
              f"{np.nanmedian([r['after_nn'] for r in recs]):.4f} ({time.time()-t0:.0f}s)", flush=True)
    fp = DATA_DIR / args.out
    fp.write_text(json.dumps(out))
    print(f"wrote {fp} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()

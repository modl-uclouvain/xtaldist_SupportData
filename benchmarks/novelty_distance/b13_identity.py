"""N13 full run, CPU step (NOVELTY_REFRAME_PLAN.md components A and B).

Builds the query sets once and stores them, so the GPU energy step (b13_energy.py) and the
analysis (b13_analyze.py) use identical structures:
  train_iso, train_super, train_noise_{0.01,0.03,0.10}  n_control training structures each
  test                                                   MP-20 test, 5k subsample (gen_sets/mp20)
  gen_<model>                                            xtalmet 5k subsamples (gen_sets/mp20)
For every structure: R (k=50, lambda=0.5, lc) distance to the 5 nearest MP-20 training
structures (L-inf on f_R), the block setting the nearest distance, and StructureMatcher
(pymatgen defaults) against those 5. Resumable per chunk of --chunk structures.

Run (novelty_env):  python b13_identity.py --n-jobs 32 [--limit 100 --tag _test]
Outputs: data/n13_full<tag>/sets/<name>.pkl, data/n13_full<tag>/A/<name>_<chunk>.json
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

from b13_pilot import GENERATORS, NOISE_A, cart_noise, featurize, sm_match, top5  # noqa: E402
from ndutils.corruptions import isometry, make_supercell  # noqa: E402
from ndutils.paths import DATA_DIR  # noqa: E402
from ndutils.rfeatures import load_static_embeddings  # noqa: E402
from ndutils.structures import load_mp20  # noqa: E402

GEN_SETS = DATA_DIR / "gen_sets" / "mp20"
F_TRAIN = DATA_DIR / "n13_pilot_cache" / "main" / "f_train.npy"  # same featuriser settings


def build_sets(train, ok_train, n_control, limit, rng):
    pick = rng.choice(np.flatnonzero(ok_train), size=n_control, replace=False)
    sets = {"train_iso": ([isometry(train[i], rng) for i in pick], pick),
            "train_super": ([make_supercell(train[i], rng) for i in pick], pick)}
    for a in NOISE_A:
        sets[f"train_noise_{a:.2f}"] = ([cart_noise(train[i], a, rng) for i in pick], pick)
    with open(GEN_SETS / "clean_test.pkl", "rb") as fh:
        sets["test"] = (pickle.load(fh)["structures"], None)
    for m in GENERATORS:
        with open(GEN_SETS / f"xtalmet_{m}.pkl", "rb") as fh:
            sets[f"gen_{m}"] = (pickle.load(fh)["structures"], None)
    if limit:
        sets = {k: (s[:limit], None if p is None else p[:limit]) for k, (s, p) in sets.items()}
    return sets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-control", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=None, help="structures per set (testing)")
    ap.add_argument("--chunk", type=int, default=500)
    ap.add_argument("--n-jobs", type=int, default=32)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    t0 = time.time()
    root = DATA_DIR / f"n13_full{args.tag}"
    (root / "sets").mkdir(parents=True, exist_ok=True)
    (root / "A").mkdir(exist_ok=True)

    train, _ = load_mp20("train", seed=0)
    emb = load_static_embeddings()
    F_train = np.load(F_TRAIN) if F_TRAIN.exists() else featurize(train, emb, args.n_jobs)
    if len(F_train) != len(train):
        raise ValueError("cached training features do not match the training split")
    ok_train = np.isfinite(F_train).all(1)
    ref_idx = np.flatnonzero(ok_train)
    F_ref = F_train[ok_train]
    print(f"[ref] {ok_train.sum()}/{len(train)} training structures ({time.time()-t0:.0f}s)", flush=True)

    names_file = root / "sets" / "_names.json"
    if names_file.exists():
        names = json.loads(names_file.read_text())
    else:
        sets = build_sets(train, ok_train, args.n_control, args.limit, np.random.default_rng(0))
        for name, (S, src) in sets.items():
            with open(root / "sets" / f"{name}.pkl", "wb") as fh:
                pickle.dump({"structures": S, "source_train_index": src}, fh)
        names = list(sets)
        names_file.write_text(json.dumps(names))
        del sets
    print(f"[sets] {names} ({time.time()-t0:.0f}s)", flush=True)

    for name in names:
        with open(root / "sets" / f"{name}.pkl", "rb") as fh:
            d = pickle.load(fh)
        S, src = d["structures"], d["source_train_index"]
        for c0 in range(0, len(S), args.chunk):
            fp = root / "A" / f"{name}_{c0:05d}.json"
            if fp.exists():
                continue
            Sc = S[c0:c0 + args.chunk]
            F = featurize(Sc, emb, args.n_jobs)
            ok = np.isfinite(F).all(1)
            nn_d = np.full((len(Sc), 5), np.nan)
            nn_i = np.full((len(Sc), 5), -1)
            blocks = ["failed"] * len(Sc)
            matches = [[] for _ in Sc]
            if ok.any():
                d5, i5, blk = top5(F[ok], F_ref)
                rows = np.flatnonzero(ok)
                nn_d[rows], nn_i[rows] = d5, ref_idx[i5]
                for r, b in zip(rows, blk):
                    blocks[r] = b
                res = Parallel(n_jobs=args.n_jobs)(
                    delayed(sm_match)(Sc[r], [train[j] for j in nn_i[r]]) for r in rows)
                for r, m in zip(rows, res):
                    matches[r] = m
            rec = {"start": c0, "f_r": F.tolist(), "nn_dist": nn_d.tolist(),
                   "nn_train_index": nn_i.tolist(), "nn_block": blocks, "sm_match_ranks": matches}
            if src is not None:
                rec["source_train_index"] = np.asarray(src)[c0:c0 + args.chunk].tolist()
            tmp = fp.with_suffix(".tmp")
            tmp.write_text(json.dumps(rec))
            tmp.rename(fp)
            print(f"[A] {name} {c0}-{c0+len(Sc)}: median nn {np.nanmedian(nn_d[:,0]):.4f}, "
                  f"SM copy {np.mean([len(m) > 0 for m in matches]):.2f} ({time.time()-t0:.0f}s)",
                  flush=True)
    print(f"done ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()

"""P1b (COMPUTE_PLAN_20261121.md): cost of the R formulations on the E8 hierarchy triplets.

Rebuilds the E8 triplets exactly as benchmarks/metric_properties/e8_hierarchy.py does (train split,
100 families, max 12 sites, 3 reps, seed 23, MatterVial global_mean for near/far element choice,
far percentile 100): (a) distortion 1 % vs 5 % of the characteristic length along one mode,
(b) near vs far single-site substitution, (c) single vs double substitution. Each structure is
featurised under the formulations of b15_formulations.py and a triplet passes when
d(S0, S_mid) < d(S0, S_far) strictly. Pass rates with family-bootstrap 95 % intervals.

Run (novelty_env, ALEX_MP20_DIR=<xtaldist_inv/data/alex_mp_20>):  python b15b_hierarchy.py --n-jobs 32  ->  data/n15b_hierarchy.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent / "metric_properties"))

import b15_formulations as b15  # noqa: E402
import e8_hierarchy as e8  # noqa: E402
from ndutils.paths import DATA_DIR  # noqa: E402

FORMS = ["F0", "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F9", "F10"]


def triplets_for_family(fam, seed, pool, n_reps=3, far_pct=100.0):
    from xtaldist.embeddings import Embedding, load_embeddings
    emb = load_embeddings(Embedding("mattervial"), descriptor="global_mean")
    s0 = e8.e1.record_to_structure(fam["record"])
    els = sorted({x.specie.symbol for x in s0})
    if not all(e in emb for e in els):
        return []
    out = []
    for rep in range(n_reps):
        rng = np.random.default_rng(seed * 1000 + rep)
        smid, sfar = e8.distortion_variants(s0, rng)
        out.append(("a_distortion", s0, smid, sfar))
    rng = np.random.default_rng(seed * 1000 + 777)
    targets = els if len(els) <= n_reps else list(rng.choice(els, size=n_reps, replace=False))
    for elem in targets:
        near, far, _, _ = e8.near_far_elements(elem, emb, pool, far_pct)
        if near is None:
            continue
        out.append(("b_substitution", s0, e8.substitute(s0, {elem: near}), e8.substitute(s0, {elem: far})))
        others = [e for e in els if e != elem]
        if not others:
            continue
        near2, _, _, _ = e8.near_far_elements(others[0], emb, pool, far_pct)
        if near2 is None:
            continue
        out.append(("c_double_substitution", s0, e8.substitute(s0, {elem: near}),
                    e8.substitute(s0, {elem: near, others[0]: near2})))
    return out


def featurise(form, structs, n_jobs):
    from ndutils import rfeatures as rf
    base = form if form in ("F1", "F2", "F3", "F4", "F9") else "F0"
    if base == "F9":
        from xtaldist import structure_to_rext

        def one(s):
            try:
                v = np.asarray(structure_to_rext(s, k=40, with_metadata=False).vector(), float)
                aug = rf.build_augmented(s.cart_coords, np.zeros((len(s), 1)), 0.0)
                v[-5:] = rf.gauss_feature(s, float(rf.compute_amd(s, aug, 1, w_chem=0.0)[0]))
                return v
            except Exception:
                return None
    else:
        cfg = {"F0": dict(emb="mv832", w=0.5), **b15.FEATURISED}[base]
        emb = b15._embedding(cfg["emb"])

        def one(s):
            try:
                return rf.f_r_vector(rf.r_descriptor(s, emb, k=b15.K, w_chem=cfg["w"], scale="lc"))
            except Exception:
                return None
    rows = Parallel(n_jobs=n_jobs, batch_size=8)(delayed(one)(s) for s in structs)
    dim = next(len(r) for r in rows if r is not None)
    return np.vstack([r if r is not None else np.full(dim, np.nan) for r in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=32)
    ap.add_argument("--forms", nargs="+", default=FORMS)
    ap.add_argument("--out", type=Path, default=DATA_DIR / "n15b_hierarchy.json")
    args = ap.parse_args()
    fp = args.out
    if fp.exists():
        raise FileExistsError(fp)
    records = e8.load_records(e8.DEFAULT_PARQUET_DIR, ["train"])
    fams = e8.select_families(records, 100, max_sites=12, seed=23)
    from pymatgen.core.periodic_table import Element
    seen = set()
    for r in records[:200000]:
        seen.update(int(x) for x in r["atomic_numbers"])
    pool = sorted({Element.from_Z(z).symbol for z in seen})
    trip = Parallel(n_jobs=args.n_jobs)(delayed(triplets_for_family)(f, 23 + i, pool)
                                        for i, f in enumerate(fams))
    T = [(fi, t[0], t[1], t[2], t[3]) for fi, ts in enumerate(trip) for t in ts]
    structs = [x for (_, _, a, b, c) in T for x in (a, b, c)]
    print(f"{len(fams)} families, {len(T)} triplets, {len(structs)} structures", flush=True)
    out = {"n_families": len(fams), "n_triplets": len(T), "forms": {}}
    rng = np.random.default_rng(0)
    feats = {}
    for form in args.forms:
        base = form if form in ("F1", "F2", "F3", "F4") else ("F9" if form.startswith("F9") else "F0")
        if base not in feats:
            feats[base] = featurise(base, structs, args.n_jobs)
        X = feats[base].reshape(len(T), 3, -1)
        Xt, okt = b15.rows_for(form, "train")  # z-score statistics for F5 / F9
        Tf, norm = b15.metric_for(form, Xt)
        Z = Tf(X.reshape(-1, X.shape[-1])).reshape(X.shape[0], X.shape[1], -1)
        dmid = b15.pair_dist(Z[:, 0], Z[:, 1], norm)
        dfar = b15.pair_dist(Z[:, 0], Z[:, 2], norm)
        ok = np.isfinite(dmid) & np.isfinite(dfar)
        passed = (dmid < dfar) & ok
        res = {}
        for ttype in ("a_distortion", "b_substitution", "c_double_substitution", "all"):
            m = np.array([t[1] == ttype or ttype == "all" for t in T]) & ok
            fam_ids = np.array([t[0] for t in T])[m]
            p = passed[m]
            uf = np.unique(fam_ids)
            boots = []
            for _ in range(2000):
                pick = rng.choice(uf, size=len(uf), replace=True)
                sel = np.concatenate([np.flatnonzero(fam_ids == f) for f in pick])
                boots.append(p[sel].mean())
            res[ttype] = {"pass_rate": float(p.mean()), "lo": float(np.percentile(boots, 2.5)),
                          "hi": float(np.percentile(boots, 97.5)), "n": int(m.sum())}
        out["forms"][form] = res
        print(form, {k: round(v["pass_rate"], 3) for k, v in res.items()}, flush=True)
    fp.write_text(json.dumps(out, indent=1))
    print(f"wrote {fp}")


if __name__ == "__main__":
    main()

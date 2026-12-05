"""Which R_ext configuration produced collaborator/retrieval_experiment/top20_Rext.csv? (2026-11-28)

The supplementary text says "R_ext (k=50, lambda=0.5, lc)"; the protocol (EXTREME_PROPERTY_QUERIES.md,
REXT_GUIDE.md) says k=40, PCA-15 chemical AMD, NMF-30 composition. The output files do not record k.
Featurise all 75,993 JARVIS-DFT-3D structures with structure_to_rext at k=40 and k=50, then for every query of
top20_Rext.csv recompute the top-20 under Euclidean distance on raw and on z-scored vectors, and report the
overlap of the neighbour lists and the agreement of the distances with the CSV.
Run (xtaldist_env, CPU): python collaborator/verify_extreme_rext_k.py --n-jobs 128
Output: collaborator/retrieval_experiment/verify_rext_k.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
JCSV = HERE.parents[1] / "xtaldist_experiments" / "jarvis_evaluation" / "data" / "jarvis_dft_3d_with_structures.csv"


def _feat(sjson, k):
    from pymatgen.core import Structure
    from xtaldist.representation import structure_to_rext
    return np.asarray(structure_to_rext(Structure.from_dict(json.loads(sjson)), k=k).vector(), float)


def feat(sjson, k):
    """Featurise in a forked child: a few structures crash the native neighbour search (SIGSEGV), which would
    otherwise kill the joblib worker; such structures count as not featurised."""
    import multiprocessing as mp
    ctx = mp.get_context("fork")
    a, b = ctx.Pipe(duplex=False)

    def run():
        try:
            b.send(_feat(sjson, k))
        except Exception:
            b.send(None)
    pr = ctx.Process(target=run)
    pr.start()
    out = a.recv() if a.poll(600) else None
    pr.join(5)
    if pr.is_alive():
        pr.kill()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=128)
    args = ap.parse_args()
    top = pd.read_csv(HERE / "retrieval_experiment" / "top20_Rext.csv")
    top = top[top["dedup"] == "all"]
    df = pd.read_csv(JCSV, usecols=["jid", "structure"], low_memory=False)
    out = {}
    for k in (40, 50):
        cache = HERE / "retrieval_experiment" / f"rext_k{k}_vectors.npy"
        if cache.exists():
            X = np.load(cache)
        else:
            vs = Parallel(n_jobs=args.n_jobs, batch_size=64)(delayed(feat)(s, k) for s in df["structure"])
            dim = next(len(v) for v in vs if v is not None)
            X = np.full((len(vs), dim), np.nan)
            for i, v in enumerate(vs):
                if v is not None:
                    X[i] = v
            np.save(cache, X)
        ok = np.isfinite(X).all(1)
        jid = df["jid"].to_numpy()[ok]
        Xo = X[ok]
        mu, sd = Xo.mean(0), Xo.std(0)
        sd[sd == 0] = 1.0
        res = {"dim": int(X.shape[1]), "featurised": int(ok.sum())}
        for mode, Z in (("raw", Xo), ("zscore", (Xo - mu) / sd)):
            pos = {j: i for i, j in enumerate(jid)}
            overlaps, rel = [], []
            for q, g in top.groupby("query"):
                if q not in pos:
                    continue
                d = np.linalg.norm(Z - Z[pos[q]], axis=1)
                order = np.argsort(d)
                mine = [jid[i] for i in order if jid[i] != q][:20]
                overlaps.append(len(set(mine) & set(g["jid"])) / 20)
                for _, r in g.iterrows():
                    if r["jid"] in pos:
                        rel.append(abs(d[pos[r["jid"]]] - r["dist"]) / max(r["dist"], 1e-12))
            res[mode] = {"queries": len(overlaps), "mean_overlap_at_20": float(np.mean(overlaps)),
                         "median_rel_dist_error": float(np.median(rel))}
        out[f"k{k}"] = res
        print(k, json.dumps(res), flush=True)
    (HERE / "retrieval_experiment" / "verify_rext_k.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

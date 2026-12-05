"""N14: StructureMatcher against the 5 nearest training structures by the TNovD/CFTD GNN embedding.

b13_identity.py ran StructureMatcher only on the 5 nearest training structures by R, so the copy
labels used to score copy detection were found through R. This adds the copies found through the
GNN embedding (5 nearest of the 20k TNovD reference, Euclidean on the L2-normed embedding), for the
raw test and generator sets, so copy detection can be scored against the union of both label sets.

Run (novelty_env):  python b14_sm_gnn.py --n-jobs 32   ->  data/n14_sm_gnn.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from b13_pilot import sm_match  # noqa: E402
from ndutils.paths import DATA_DIR  # noqa: E402
from ndutils.structures import load_mp20  # noqa: E402

FEATS = DATA_DIR / "features"
SETS = {"test": "clean_test", **{f"gen_{g}": f"xtalmet_{g}" for g in
        ["mattergen", "diffcsp", "diffcsppp", "cdvae", "adit", "chemeleon"]}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=32)
    args = ap.parse_args()
    t0 = time.time()
    import pickle
    ref, ref_df = load_mp20("train", n=20000, seed=42)
    gdf = pd.read_parquet(FEATS / "n1_gnn" / "train_20000.parquet")
    if not (gdf["material_id"].to_numpy() == ref_df["material_id"].to_numpy()).all():
        raise ValueError("GNN reference rows do not follow load_mp20(train, 20000, 42)")
    G = np.vstack(gdf["cftd_gnn"])
    okr = np.flatnonzero(np.isfinite(G).all(1))
    G = G[okr]
    out = {"reference": "mp20 train 20k (seed 42)", "sets": {}}
    for s, raw in SETS.items():
        with open(DATA_DIR / "n13_full" / "sets" / f"{s}.pkl", "rb") as fh:
            S = pickle.load(fh)["structures"]
        q = pd.read_parquet(FEATS / "b2_mp20" / f"{raw}.parquet")
        Q = np.vstack(q["cftd_gnn"])
        rows = [int(m[3:]) for m in q["material_id"]]
        ok = np.isfinite(Q).all(1)
        nn = np.full((len(S), 5), -1)
        Qo = Q[ok]
        for a in range(0, len(Qo), 1000):
            qa = Qo[a:a + 1000]
            d = (qa ** 2).sum(1)[:, None] + (G ** 2).sum(1)[None] - 2 * qa @ G.T
            nn_rows = np.argsort(d, 1)[:, :5]
            for r, k in zip(np.asarray(rows)[ok][a:a + 1000], nn_rows):
                nn[r] = okr[k]
        res = Parallel(n_jobs=args.n_jobs)(
            delayed(sm_match)(S[i], [ref[j] for j in nn[i]]) if nn[i, 0] >= 0 else delayed(list)()
            for i in range(len(S)))
        out["sets"][s] = {"nn_material_id": [[str(ref_df["material_id"].iloc[j]) for j in r] if r[0] >= 0
                                             else [] for r in nn],
                          "sm_match_ranks": res}
        print(f"[{s}] SM copy via GNN top-5 {np.mean([len(m) > 0 for m in res]):.3f} "
              f"({time.time()-t0:.0f}s)", flush=True)
    fp = DATA_DIR / "n14_sm_gnn.json"
    fp.write_text(json.dumps(out))
    print(f"wrote {fp}")


if __name__ == "__main__":
    main()

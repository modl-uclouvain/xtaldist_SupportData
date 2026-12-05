"""T2(a): rank of the true (N, SG) pair in the (N, SG) classifier output for the held-out rows.

Reads state['nsg'] = (top_n, top_sg, {'n_probs', 'sg_probs'}) written by the nsg stage with --top_n K
(K classes of N and K of SG kept). The decoder forms the grid top_n[:k] x top_sg[:k] (k^2 pairs), so the true
pair is included at k x k iff rank(N) <= k and rank(SG) <= k. Also reports the rank of the true pair when the
K^2 pairs are ordered by P(N) P(SG).

Usage: python heldout/wide/nsg_inclusion.py STATE_ROOT [--rows eval_sets/ht/ht_rows.csv] [--out json]
"""
import argparse
import glob
import json
import os
import pickle

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("state_root")
ap.add_argument("--rows", default="eval_sets/ht/ht_rows.csv")
ap.add_argument("--out", default=None)
a = ap.parse_args()

gt = pd.read_csv(a.rows).set_index("row")
recs = []
for fp in glob.glob(os.path.join(a.state_root, "*", "state", "*.pkl")):
    row = int(os.path.basename(fp)[:-4])
    st = pickle.load(open(fp, "rb"))
    if "nsg" not in st:
        continue
    top_n, top_sg, pr = st["nsg"]
    K = len(top_n)
    tn, ts = int(gt.loc[row, "N"]), int(gt.loc[row, "sg"])
    rn = int(np.where(top_n == tn)[0][0]) + 1 if tn in top_n else K + 1  # K+1 = beyond the stored top K
    rs = int(np.where(top_sg == ts)[0][0]) + 1 if ts in top_sg else K + 1
    joint = np.outer(pr["n_probs"], pr["sg_probs"]).ravel()
    order = np.argsort(-joint)
    if rn <= K and rs <= K:
        rj = int(np.where(order == (rn - 1) * K + (rs - 1))[0][0]) + 1
    else:
        rj = K * K + 1
    recs.append(dict(row=row, group=gt.loc[row, "group"], N=tn, sg=ts, rank_n=rn, rank_sg=rs, rank_joint=rj,
                     p_n_true=float(pr["n_probs"][rn - 1]) if rn <= K else None,
                     p_sg_true=float(pr["sg_probs"][rs - 1]) if rs <= K else None))
df = pd.DataFrame(recs)
out = {"n_rows": len(df), "K_stored": int(len(top_n))}
for grp, d in [("all", df)] + list(df.groupby("group")):
    res = {"n": len(d)}
    for k in range(1, out["K_stored"] + 1):
        res[f"grid_{k}x{k}"] = float(((d.rank_n <= k) & (d.rank_sg <= k)).mean())
        res[f"n_top{k}"] = float((d.rank_n <= k).mean())
        res[f"sg_top{k}"] = float((d.rank_sg <= k).mean())
    for m in (1, 5, 10, 25, 50, 100, 225, 400):
        if m <= out["K_stored"] ** 2:
            res[f"joint_top{m}"] = float((d.rank_joint <= m).mean())
    # rows whose true pair is outside the 5x5 grid: why (N, SG or both)
    o = d[~((d.rank_n <= 5) & (d.rank_sg <= 5))]
    res["outside_5x5"] = {"n": len(o), "N_only": int(((o.rank_n > 5) & (o.rank_sg <= 5)).sum()),
                          "SG_only": int(((o.rank_n <= 5) & (o.rank_sg > 5)).sum()),
                          "both": int(((o.rank_n > 5) & (o.rank_sg > 5)).sum())}
    out[str(grp)] = res
print(json.dumps({g: {k: v for k, v in r.items() if k.startswith(("grid_", "outside", "joint_top", "n"))
                      and not k.startswith(("n_top",))} if isinstance(r, dict) else r for g, r in out.items()},
                 indent=1))
if a.out:
    json.dump(out, open(a.out, "w"), indent=1)
    df.to_csv(a.out.replace(".json", "_rows.csv"), index=False)

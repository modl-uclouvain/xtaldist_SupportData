"""Held-out structure types (COMPUTE_PLAN 2026-11-25 night): test structures whose structure type, the
(space group, Wyckoff histogram) key of the retrieval index, is absent from the training split ("unseen", all
252 with a recovered lattice) or occurs in 1-10 training structures ("rare", 252 drawn at random, seed 0).
The decoder's learned models never saw an unseen type; retrieval cannot supply starts for the true candidate.
Outputs: eval_sets/ht/{unseen,rare}_N{NN}.npy (test-cache rows) and eval_sets/ht/ht_rows.csv.
Run (orb_env): python heldout/ht_make_sets.py
"""
import pickle
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
INV = Path(__file__).resolve().parents[1]
idx = pickle.load(open(INV / "common/cache/retrieval_index_k50.pkl", "rb"))
cnt = {k: len(v[1]) for k, v in idx.items()}
with h5py.File(INV / "common/cache/test_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5", "r") as f:
    sg, n = f["sg"][:], f["count"][:]
    wh = np.rint(f["wyckoff_hist"][:]).astype(np.int16)
    lat = np.isfinite(f["lattice_params"][:]).all(1)
c = np.array([cnt.get((int(a), b.tobytes()), 0) for a, b in zip(sg, wh)])
unseen = np.flatnonzero((c == 0) & lat)
rare_all = np.flatnonzero((c >= 1) & (c <= 10) & lat)
rare = np.sort(np.random.default_rng(0).choice(rare_all, len(unseen), replace=False))
out = INV / "eval_sets" / "ht"
out.mkdir(parents=True, exist_ok=True)
rows = []
for name, r in (("unseen", unseen), ("rare", rare)):
    for N in range(2, 21):
        m = r[n[r] == N]
        np.save(out / f"{name}_N{N:02d}.npy", m)
        rows += [dict(group=name, row=int(i), N=N, sg=int(sg[i]), n_train_type=int(c[i])) for i in m]
pd.DataFrame(rows).to_csv(out / "ht_rows.csv", index=False)
print(pd.DataFrame(rows).groupby("group").N.value_counts().unstack(0).fillna(0).astype(int).T.to_string())

"""Recompute E6 dedup components (chunked brute force, exact refinement)."""
import json, sys, numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
D = "/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance/data/"
c = np.load(D + "n4_cache_lc/alex_mp20_val_all.npz"); F, ok = c["feats"], c["ok"]
t = np.load(D + "n9_cache/train_lc.npz"); tr, tok = t["rows"], t["ok"]
mu = np.nanmean(tr[tok], 0); sd = np.nanstd(tr[tok], 0) + 1e-12
Z = (F[ok] - mu) / sd; n = len(Z)
TAUS = [0.10, 0.15, 0.192, 0.20, 0.25, 0.30]
out = {"n": int(n)}
for name, ZZ in [("R_eucl", Z), ("R_crys", np.ascontiguousarray(Z[:, 0:51]))]:
    sq = (ZZ ** 2).sum(1); I, J, Dd = [], [], []
    for s in range(0, n, 2000):
        e = min(n, s + 2000)
        d2 = sq[s:e, None] + sq[None, :] - 2 * ZZ[s:e] @ ZZ.T
        r, cc = np.nonzero(d2 <= 0.32 ** 2); r = r + s
        m = cc > r; r, cc = r[m], cc[m]
        dex = np.linalg.norm(ZZ[r] - ZZ[cc], axis=1)
        k = dex <= 0.30 + 1e-12
        I.append(r[k]); J.append(cc[k]); Dd.append(dex[k])
    I, J, Dd = map(np.concatenate, (I, J, Dd))
    for tau in TAUS:
        m = Dd <= tau
        g = coo_matrix((np.ones(m.sum()), (I[m], J[m])), shape=(n, n))
        _, lab = connected_components(g, directed=False)
        sizes = np.bincount(lab); big = sizes[sizes >= 2]; inc = int(big.sum())
        rec = dict(n_pairs=int(m.sum()), n_components=int(len(big)), largest=int(big.max()),
                   n_in_components=inc, frac_with_neighbour=inc / n,
                   frac_kept_after_dedup=(n - inc + len(big)) / n,
                   one_minus_ncomp_over_n=(n - len(big)) / n)
        out[f"{name}_{tau:.3f}"] = rec; print(name, tau, rec, flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)

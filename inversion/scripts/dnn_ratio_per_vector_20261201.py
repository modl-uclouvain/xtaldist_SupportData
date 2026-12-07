"""Per-vector distance-to-training ratios for the samplers and the generator (2026-12-01/07).

Same computation as inversion/latent/common_dnn_ratio.py, but stores the
per-vector ratios, for the distribution panel of fig_inversion_v6.  For every
sampled vector: standardised L2 distance to the nearest training vector of the
same N, divided by the median distance of test-split vectors of that N to
their nearest training vector.  Standardisation, training rows and test
reference are those of the generator (r_flow.load, mean and standard
deviation stored in flow/ckpt/best.pt).  Medians must reproduce
inversion/results/20261127/common_dnn_ratio.json (checked at run time).

The heavy data (caches, checkpoint, sampled vectors) lives in the companion
experiment directory xtaldist_inv, not in this repository copy.

Run (orb_env, CPU):
    python inversion/scripts/dnn_ratio_per_vector_20261201.py
Output: inversion/results/20261130/dnn_ratio_per_vector.json
"""
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

INV_DATA = Path("/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv")
OUT = Path(__file__).resolve().parents[1] / "results" / "20261130" / "dnn_ratio_per_vector.json"
CACHE = INV_DATA / "common" / "cache"
TRAIN = CACHE / "train_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5"
TEST = CACHE / "test_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5"
CKPT = INV_DATA / "latent" / "flow" / "ckpt" / "best.pt"
L3 = INV_DATA / "latent" / "l3"
NMAX_MODEL = 20
MEDIAN_CHECK = {"flow_t0.4+flow_t0.4_s1": 1.1995124841727705,
                "local660": 0.5066846483123651, "gauss660": 2.8568571425129266}


def load(path):
    with h5py.File(path, "r") as f:
        x = f["r_vector"][:].astype(np.float32)
        n = f["count"][:].astype(np.int64)
        ok = np.isfinite(f["lattice_params"][:]).all(1) & np.isfinite(x).all(1) & (n <= NMAX_MODEL)
    return x, n, ok


def nearest(xq, nq, xtr, ntr):
    """Distance to the nearest training vector of the same N (sklearn brute force)."""
    from sklearn.neighbors import NearestNeighbors
    d = np.full(len(xq), np.inf, dtype=np.float64)
    for N in np.unique(nq):
        q = np.where(nq == N)[0]
        t = xtr[ntr == N]
        if len(t) == 0:
            continue
        nn = NearestNeighbors(n_neighbors=1, algorithm="brute", n_jobs=-1).fit(t)
        dist, _ = nn.kneighbors(xq[q])
        d[q] = dist[:, 0]
    return d


def main():
    st = torch.load(CKPT, map_location="cpu", weights_only=False)
    mu, sd = st["mu"].astype(np.float64), st["sd"].astype(np.float64)
    xtr, ntr, oktr = load(TRAIN)
    Ztr = ((xtr[oktr] - mu) / sd).astype(np.float32)
    ntr = ntr[oktr]
    xte, nte, okte = load(TEST)
    sel = okte & (nte >= 2) & (nte <= 12)
    dte = nearest(((xte[sel] - mu) / sd).astype(np.float32), nte[sel], Ztr, ntr)
    ref = {int(N): float(np.median(dte[nte[sel] == N])) for N in np.unique(nte[sel])}
    out = {"reference": "median distance of test vectors of the same N to their nearest training vector",
           "d_nn_test_median_by_N": ref, "sets": {}}
    rte = dte / np.array([ref[int(k)] for k in nte[sel]])
    out["sets"]["test"] = {"samples": int(sel.sum()), "d_nn_ratio_median": float(np.median(rte)),
                           "count": nte[sel].tolist(),
                           "ratio": [round(float(v), 4) for v in rte]}
    print("test", out["sets"]["test"]["d_nn_ratio_median"], flush=True)
    for s in ["flow_t0.4+flow_t0.4_s1", "local660", "gauss660"]:
        xs, ns = [], []
        for p in s.split("+"):
            with h5py.File(L3 / p / "l3_cache.h5", "r") as f:
                xs.append(f["r_vector"][:].astype(np.float64))
                ns.append(f["count"][:].astype(np.int64))
        x, n = np.concatenate(xs), np.concatenate(ns)
        d = nearest(((x - mu) / sd).astype(np.float32), n, Ztr, ntr)
        r = d / np.array([ref[int(k)] for k in n])
        med = float(np.median(r))
        if abs(med - MEDIAN_CHECK[s]) > 2e-3:
            raise ValueError(f"{s}: median {med} does not reproduce {MEDIAN_CHECK[s]}")
        out["sets"][s] = {"samples": int(len(x)), "d_nn_ratio_median": med,
                          "count": n.tolist(), "ratio": [round(float(v), 4) for v in r]}
        print(s, med, flush=True)
    OUT.write_text(json.dumps(out))
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()

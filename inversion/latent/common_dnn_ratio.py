"""Distance to the training data on one scale for the samplers and the generator (2026-11-28).

For every sampled vector of latent/l3/<set>/l3_cache.h5: standardised L2 distance to the nearest training vector of
the same N, divided by the median distance of test-split vectors of that N to their nearest training vector (the
reference of flow/r_flow.py). Standardisation, training rows and test reference are those of the generator
(r_flow.load, mean and standard deviation stored in flow/ckpt/best.pt), so flow_t0.4 reproduces its
flow_diagnostics.json ratio (1.21), which serves as a check.
Run (orb_env, CPU): python latent/common_dnn_ratio.py gauss660 local660 flow_t0.4 flow_t0.4_s1 flow_t0.4+flow_t0.4_s1
("A+B" pools independent samples.)
Output: latent/l3/common_dnn_ratio.json
"""
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "flow")]
from r_flow import CKPT, TEST, TRAIN, load, nearest  # noqa: E402


def main():
    st = torch.load(CKPT / "best.pt", map_location="cpu", weights_only=False)
    mu, sd = st["mu"].astype(np.float64), st["sd"].astype(np.float64)
    xtr, ntr, oktr = load(TRAIN)
    Ztr = ((xtr[oktr] - mu) / sd).astype(np.float32)
    ntr = ntr[oktr]
    xte, nte, okte = load(TEST)
    sel = okte & (nte >= 2) & (nte <= 12)
    _, dte = nearest(((xte[sel] - mu) / sd).astype(np.float32), nte[sel], Ztr, ntr, "cpu")
    ref = {int(N): float(np.median(dte[nte[sel] == N])) for N in np.unique(nte[sel])}
    out = {"reference": "median distance of test vectors of the same N to their nearest training vector",
           "d_nn_test_median_by_N": ref, "sets": {}}
    for s in sys.argv[1:]:
        xs, ns = [], []
        for p in s.split("+"):  # "A+B": pooled independent samples
            with h5py.File(HERE / "l3" / p / "l3_cache.h5", "r") as f:
                xs.append(f["r_vector"][:].astype(np.float64))
                ns.append(f["count"][:].astype(np.int64))
        x, n = np.concatenate(xs), np.concatenate(ns)
        _, d = nearest(((x - mu) / sd).astype(np.float32), n, Ztr, ntr, "cpu")
        r = d / np.array([ref[int(k)] for k in n])
        out["sets"][s] = {"samples": len(x), "d_nn_ratio_median": float(np.median(r)),
                          "d_nn_ratio_by_N": {int(k): float(np.median(r[n == k])) for k in np.unique(n)}}
        print(s, out["sets"][s]["d_nn_ratio_median"], flush=True)
    (HERE / "l3" / "common_dnn_ratio.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

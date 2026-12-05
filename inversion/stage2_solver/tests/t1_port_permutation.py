"""Permutation control for the full T1 port check (S-C0, g304), added 2026-12-03 after the check.

t1_port_check.py --full requires per-cell R>mace agreement >= 95 % with his heldout_ablation.jsonl. His starts cannot be
regenerated (pyxtal 1.1.1 ignores the seed), so the 32 starts of a cell in his run and in ours are different random
draws and per-cell agreement is limited by start sampling even for an identical method. Null hypothesis: his and our
starts of a cell are exchangeable (same method). For every cell the 64 starts are pooled and split at random into two
groups of the original sizes; the agreement of the two groups' R>mace outcomes over the 304 cells gives the null
distribution, compared with the observed agreement. Selectors and e_true as in t1_port_check.py.
Usage: t1_port_permutation.py ORACLE_S-C0.jsonl OUT.json [n_perm=200]
"""
import json
import sys

import numpy as np

import t1_port_check  # sets sys.path for gm_code
from ablation_analysis import selectors
from t1_port_check import his


def sel(starts, e):
    return (selectors({"starts": starts, "e_true": e}) or {}).get("R>mace", 0)


def main(path, out, n_perm=200):
    ours = {int(r["gm_row_id"]): r for r in map(json.loads, open(path)) if r["config"] == "S-C0"}
    H = his()
    obs = sum(sel(r["starts"], r.get("e_true")) == sel(H[i]["starts"], H[i].get("e_true")) for i, r in ours.items())
    rng = np.random.default_rng(0)
    null = []
    for _ in range(n_perm):
        ag = 0
        for i, r in sorted(ours.items()):
            pool, n = r["starts"] + H[i]["starts"], len(r["starts"])
            p = rng.permutation(len(pool))
            ag += sel([pool[j] for j in p[:n]], r.get("e_true")) == sel([pool[j] for j in p[n:]], r.get("e_true"))
        null.append(ag)
    null = np.array(null)
    res = {"cells": len(ours), "observed_agreement": int(obs), "observed_frac": obs / len(ours), "n_perm": n_perm,
           "seed": 0, "null_mean": float(null.mean()), "null_mean_frac": float(null.mean() / len(ours)),
           "null_p05": float(np.percentile(null, 5)), "null_p95": float(np.percentile(null, 95)),
           "p_null_le_observed": float((null <= obs).mean()), "threshold_frac_t1_port_check": 0.95}
    json.dump(res, open(out, "w"), indent=1)
    print(res)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 200)

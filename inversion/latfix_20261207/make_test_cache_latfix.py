"""Test cache of the Zenodo deposit with the revised cells (2026-12-10): copy of the Alexandria-MP-20 test cache with
lattice_params replaced on the changed rows of the evaluation rerun (cache_eval_latfix.h5, rows/rerun_rows.json) and
of the held-out rerun (heldout/cache_latfix.h5, heldout/rows/rerun_rows.json), i.e. the cells the paper's evaluation
and held-out numbers use. Every other dataset and row is byte-identical to the original (checked).
Usage (from xtaldist_inv): python latfix_20261207/make_test_cache_latfix.py <out.h5>"""
import json
import shutil
import sys

import h5py
import numpy as np

SRC = "common/cache/test_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5"
OUT = sys.argv[1]
PARTS = [("latfix_20261207/cache_eval_latfix.h5", "latfix_20261207/rows/rerun_rows.json"),
         ("latfix_20261207/heldout/cache_latfix.h5", "latfix_20261207/heldout/rows/rerun_rows.json")]
shutil.copyfile(SRC, OUT)  # a new file, never a link to the run cache
changed = {}
with h5py.File(OUT, "r+") as f:
    lp = f["lattice_params"]
    for cache, rows in PARTS:
        rr = json.load(open(rows))["changed"]
        with h5py.File(cache, "r") as g:
            for r in rr:
                v = g["lattice_params"][r]
                assert r not in changed or np.array_equal(changed[r], v), r
                lp[r] = v
                changed[r] = v
with h5py.File(SRC, "r") as a, h5py.File(OUT, "r") as b:
    for k in a:
        if k == "lattice_params":
            x, y = a[k][:], b[k][:]
            diff = set(np.where(~((x == y) | (np.isnan(x) & np.isnan(y))).all(1))[0].tolist())
            assert diff <= set(changed), sorted(diff - set(changed))[:5]
            print("lattice_params rows differing from the original:", len(diff), "of", len(changed), "replaced")
        else:
            assert np.array_equal(a[k][:], b[k][:]), k
print("written", OUT)

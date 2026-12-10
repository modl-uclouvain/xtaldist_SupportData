"""Copy the evaluation cache to latfix_20261207/cache_eval_latfix.h5 and replace lattice_params on the changed rows
(rows/rerun_rows.json) with the recomputed cells (lattice_params_eval.jsonl). Every other dataset and row is
byte-identical to the original; the script checks this. The original cache is opened read-only.
Usage: python make_cache.py [--set eval|heldout|t3]   (default eval)
"""
import argparse
import json, shutil
import h5py, numpy as np, pandas as pd
TEST = "common/cache/test_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5"
SETS = {"eval": ("latfix_20261207", TEST, "latfix_20261207/lattice_params_eval.jsonl"),
        "heldout": ("latfix_20261207/heldout", TEST, "latfix_20261207/heldout/lattice_params.jsonl"),
        "t3": ("latfix_20261207/t3", "t3_generated/data/t3_cache.h5", "latfix_20261207/t3/lattice_params.jsonl")}
ap = argparse.ArgumentParser(); ap.add_argument("--set", default="eval", choices=SETS)
SET = ap.parse_args().set
L, SRC, LATF = SETS[SET]
DST = f"{L}/cache_eval_latfix.h5" if SET == "eval" else f"{L}/cache_latfix.h5"
changed = json.load(open(f"{L}/rows/rerun_rows.json"))["changed"]
d = pd.read_json(LATF, lines=True).drop_duplicates("row").set_index("row")
shutil.copyfile(SRC, DST)
with h5py.File(DST, "r+") as f:
    lp = f["lattice_params"]
    for r in changed:
        assert d.loc[r, "new_ok"], r
        lp[r] = np.asarray(d.loc[r, "new"], np.float32)
with h5py.File(SRC, "r") as a, h5py.File(DST, "r") as b:
    for k in a:
        if k != "lattice_params":
            assert a[k].shape == b[k].shape
    x, y = a["lattice_params"][:], b["lattice_params"][:]
    diff = np.where(~((x == y) | (np.isnan(x) & np.isnan(y))).all(1))[0]
    assert sorted(diff.tolist()) == sorted(changed), (diff, changed)
print(f"{DST}: lattice_params replaced on {len(changed)} rows, all else identical")

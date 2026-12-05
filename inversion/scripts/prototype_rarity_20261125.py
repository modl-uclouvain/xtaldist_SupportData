"""Reconstruction success against how often the target's structure type (space group + Wyckoff histogram,
the key of the retrieval index) occurs in the training split. Final runs, k = 50.
The retrieval index and the test cache are not in inversion/results/raw; set XTALDIST_INV to the full run directory
(xtaldist_inv).
Usage (orb_env): python scripts/prototype_rarity_20261125.py results/20261125/prototype_rarity.json
"""
import collections, glob, json, os, pickle, sys
from pathlib import Path
import h5py
import numpy as np
HERE = Path(__file__).resolve().parents[1]
INV = Path(os.environ.get("XTALDIST_INV", HERE / "results" / "raw"))  # run outputs; default: copy in the repo
sys.path.insert(0, str(HERE / "diagnostics" / "failure_modes"))
from failure_modes import category  # noqa: E402
idx = pickle.load(open(INV / "common/cache/retrieval_index_k50.pkl", "rb"))
cnt = {k: len(v[1]) for k, v in idx.items()}
with h5py.File(INV / "common/cache/test_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5", "r") as f:
    sg, wh = f["sg"][:], np.rint(f["wyckoff_hist"][:]).astype(np.int16)
load = lambda d: {r["row"]: r for p in glob.glob(str(INV / d / "recon_strat_n50_recovered/N*/records.jsonl"))
                  for r in map(json.loads, open(p))}
S, R = load("pipeline_results_paper_k50_final_search"), load("pipeline_results_paper_k50_final_retr")
out = {}
for name, lo, hi in (("0", 0, 0), ("1-10", 1, 10), ("11-100", 11, 100), (">100", 101, 10**9)):
    ks = [k for k in R if lo <= cnt.get((int(sg[k]), wh[k].tobytes()), 0) <= hi]
    out[name] = {"rows": len(ks), "success_search": sum(category(S[k]) == "success" for k in ks),
                 "success_retr": sum(category(R[k]) == "success" for k in ks),
                 "true_wyckoff_in_candidates": sum(bool(R[k].get("true_wyckoff_in_candidates")) for k in ks),
                 "categories_retr": dict(collections.Counter(category(R[k]) for k in ks))}
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))

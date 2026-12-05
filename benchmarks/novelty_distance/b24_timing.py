"""N24: featurisation and search time, R against the learned featurisers, on 1,000 MP-20 test structures (seed 42).

  cpu   R (default formulation, b13_pilot.featurize) on 1 core (first 200 structures, extrapolated per structure)
        and on 32 cores (all 1,000); nearest-neighbour search of the 1,000 queries against the 27,136-structure
        training features (L-inf, numpy, 1 core), and the same-formula search used for copy detection
  gpu   GNN and MACE-MP-0b3 features (featurize_learned.py) and the ecumetric (featurize_ecumetric.py) on one
        A100, timed as subprocesses (model loading reported separately from the per-structure rate)
Run: python b24_timing.py cpu (novelty_env, shared, 32 cores) ; python b24_timing.py gpu (gpu node)
Output: data/n24_timing_<mode>.json
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from ndutils.paths import DATA_DIR  # noqa: E402

mode = sys.argv[1]
out = {"mode": mode, "n": 1000}
if mode == "cpu":
    from b13_pilot import featurize
    from b13_identity import F_TRAIN
    from ndutils.rfeatures import load_static_embeddings
    from ndutils.structures import load_mp20
    S, df = load_mp20("test", n=1000, seed=42)
    emb = load_static_embeddings()
    featurize(S[:5], emb, 1)  # warm-up
    t = time.time(); featurize(S[:200], emb, 1); out["R_1core_s_per_structure"] = (time.time() - t) / 200
    t = time.time(); F = featurize(S, emb, 32); out["R_32core_s_total"] = time.time() - t
    Ft = np.load(F_TRAIN)
    ok = np.isfinite(Ft).all(1)
    t = time.time()
    for q in F:
        np.abs(Ft[ok] - q).max(1).min()
    out["R_nn_search_s_per_query_27k"] = (time.time() - t) / len(F)
else:
    py_l = "/path/to/xtaldist_workspace/novelty_env/bin/python"
    py_e = "/path/to/xtaldist_workspace/ecumetric_env/bin/python"
    for name, cmd in (("gnn_mace", [py_l, "featurize_learned.py", "--source", "mp20:test", "--which", "mace_proj128,cftd_gnn"]),
                      ("gnn", [py_l, "featurize_learned.py", "--source", "mp20:test", "--which", "cftd_gnn"]),
                      ("ecumetric", [py_e, "featurize_ecumetric.py", "--source", "mp20:test"])):
        res = {}
        for n in (10, 1000):  # 10 structures ~ model loading + overhead
            t = time.time()
            subprocess.run(cmd + ["--n", str(n), "--out", f"/tmp/n24_{name}_{n}.parquet"], check=True, cwd=_HERE,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            res[n] = time.time() - t
        out[name] = {"s_10": res[10], "s_1000": res[1000], "s_per_structure": (res[1000] - res[10]) / 990}
print(json.dumps(out, indent=1))
(DATA_DIR / f"n24_timing_{mode}.json").write_text(json.dumps(out, indent=1))

"""N22b: ecumetric distance against polymorph energy differences (Section "Polymorph energetics").

Same 997 same-formula polymorph pairs and target |dE_hull| as the paper's table (data/n5_polymorph_stability_lc.json,
written by b5_polymorph_stability.py). Distance: Euclidean on the released ecumetric descriptor (run_b22_ecu.sh,
official pooling and scaler). Control: the projected MACE distance recomputed from data/features/t5_3_pairs.parquet
must reproduce the stored d_mace correlation.
Run (novelty_env): python b22_ecu_polymorph.py  -> data/n22_ecu_polymorph.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from ndutils.stats import corr_with_ci  # noqa: E402
from ndutils.paths import DATA_DIR  # noqa: E402

n5 = json.load(open(DATA_DIR / "n5_polymorph_stability_lc.json"))
P = n5["pairs"]
dE = np.asarray(P["dE"], float)
out = {"n_pairs": len(dE), "stored_d_mace": n5["correlations"]["d_mace"], "correlations": {}}
for name, fp, col in (("d_mace_recomputed", DATA_DIR / "features" / "t5_3_pairs.parquet", "mace_proj128"),
                      ("d_ecumetric", DATA_DIR / "features" / "n22_ecumetric" / "t5_3_pairs.parquet", None)):
    f = pd.read_parquet(fp)
    col = col or [c for c in f.columns if c != "material_id"][0]
    fm = dict(zip(f["material_id"].astype(str), f[col]))
    d = np.array([np.linalg.norm(np.asarray(fm[a]) - np.asarray(fm[b])) if a in fm and b in fm else np.nan
                  for a, b in zip(P["mat_id_A"], P["mat_id_B"])])
    out["correlations"][name] = corr_with_ci(dE, d)
    print(name, {k: out["correlations"][name][k] for k in ("spearman_rho", "bootstrap_ci_95", "n")}, flush=True)
print("stored d_mace", {k: out["stored_d_mace"][k] for k in ("spearman_rho", "n")})
(DATA_DIR / "n22_ecu_polymorph.json").write_text(json.dumps(out, indent=1))

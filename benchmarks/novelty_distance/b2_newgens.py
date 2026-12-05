"""CFTD (channel-normalised) for MatterGen and DiffCSP++ under GNN and exact R.

n2_cftd_r_mp20_lc.json was produced before the MatterGen and DiffCSP++
sets existed.  This scores them with the stored calibration
(calibration_norm, id_norm_mean_calib_cost) and the same row masks as
b2_rescore.py, for the GNN and exact-R identity channels only.  ADiT is
rescored as a reproducibility check against the stored value.

Usage (xtaldist_env):  python b2_newgens.py
Output: data/n2_cftd_r_newgens_lc.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent.parent / "src"))

from ndutils.ot_metrics import pairwise_euclidean  # noqa: E402
from ndutils.paths import DATA_DIR  # noqa: E402
from ndutils.rfeatures import GAUSS_DIR, append_gauss, load_rext  # noqa: E402
from b2_cftd_r import cftd_score, load_feat_parquet, stack  # noqa: E402
from b2_rescore import linf_cost  # noqa: E402

CACHE = DATA_DIR / "n1_cache" / "mp20_k50_w0.5_lc"
FEATS_DIR = DATA_DIR / "features" / "b2_mp20"
PRIOR = DATA_DIR / "n2_cftd_r_mp20_lc.json"
OUT = DATA_DIR / "n2_cftd_r_newgens_lc.json"
SETS = ["xtalmet_adit", "xtalmet_mattergen", "xtalmet_diffcsppp"]


def main() -> None:
    prior = json.load(open(PRIOR))
    norm = prior["id_norm_mean_calib_cost"]
    cal = prior["calibration_norm"]
    d = np.load(CACHE / "train_10000.npz")
    ok_fr = d["ok"]
    F_a, ok_f = append_gauss(d["rows"], ok_fr, "train_10000")
    _, ok_x = load_rext("train_10000")
    feats = load_feat_parquet(FEATS_DIR / "train.parquet")
    pos = np.where(ok_fr)[0]
    ids = np.array([f"row{i}" for i in range(len(pos))])
    _, okg = stack(feats, list(ids), "cftd_gnn")
    _, okm = stack(feats, list(ids), "mace_proj128")
    joint = ok_f & ok_x
    joint[pos] &= okg & okm
    F_tr = F_a[joint]
    kid = list(ids[joint[pos]])
    G_tr, _ = stack(feats, kid, "cftd_gnn")
    M_tr, _ = stack(feats, kid, "mace_proj128")
    mace_scale = float(np.linalg.norm(M_tr, axis=1).mean())

    out = {"mace_scale": mace_scale, "n_train": int(len(F_tr)), "gen_sets": {}}
    for name in SETS:
        gname = f"gen_{name}"
        d = np.load(CACHE / f"{gname}.npz")
        F_all, ok_r = append_gauss(d["rows"], d["ok"], gname)
        _, ok_x = load_rext(gname)
        gf = load_feat_parquet(FEATS_DIR / f"{name}.parquet")
        gids = [f"row{i}" for i in range(len(F_all))]
        _, ok_g = stack(gf, gids, "cftd_gnn")
        _, ok_m = stack(gf, gids, "mace_proj128")
        keep = ok_r & ok_g & ok_m & ok_x
        order = np.where(keep)[0]
        G = np.stack([np.asarray(gf[gids[i]]["cftd_gnn"]) for i in order])
        M = np.stack([np.asarray(gf[gids[i]]["mace_proj128"]) for i in order])
        qual = pairwise_euclidean(M, M_tr) / mace_scale / norm["qual"]
        res = {"n": int(keep.sum())}
        for v, c in (("gnn", pairwise_euclidean(G, G_tr)),
                     ("r_exact", linf_cost(F_all[keep], F_tr))):
            c_ = cal[f"cftd_{v}_n"]
            res[f"cftd_{v}_n"] = dict(zip(("total", "qual", "mem"), cftd_score(
                c / norm[v], qual, c_["tau_mem"], c_["tau_qual"], c_["m"])))
        if name in prior["gen_sets"]:
            res["prior_abs_diff"] = {
                v: abs(res[f"cftd_{v}_n"]["total"]
                       - prior["gen_sets"][name][f"cftd_{v}_n"]["total"])
                for v in ("gnn", "r_exact")}
        out["gen_sets"][name] = res
        print(name, json.dumps(res), flush=True)
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print("Wrote", OUT)


if __name__ == "__main__":
    main()

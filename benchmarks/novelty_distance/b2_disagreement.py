"""N2 per-structure audit: where R and the CFTD contrastive GNN disagree.

For each scored set, every structure is matched to its nearest training
structure under the GNN identity channel (Euclidean) and under exact R
(componentwise L-infinity on the 5-block f_R vector).  Distances are
divided by each channel's mean calibration cost and compared with the
channel-normalised CFTD memorisation threshold tau_mem (both read from
n2_cftd_r_mp20_lc.json), giving a nearest-neighbour proxy of the
memorisation decision.  For structures on which the two channels
disagree, the R distance to the partner chosen by the other channel is
split into its five blocks and the block attaining the L-infinity
maximum is recorded, together with whether the pair shares its
composition (n2_null_cache composition vectors).

Light analysis (one 5000 x 9985 cost matrix per channel and set).

Usage (xtaldist_env):
  python b2_disagreement.py
Output:
  data/n2_disagreement_lc.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent.parent / "src"))

from ndutils.paths import DATA_DIR  # noqa: E402
from ndutils.rfeatures import GAUSS_DIR, append_gauss, load_rext  # noqa: E402
from b2_cftd_r import load_feat_parquet, stack  # noqa: E402

CACHE = DATA_DIR / "n1_cache" / "mp20_k50_w0.5_lc"
FEATS_DIR = DATA_DIR / "features" / "b2_mp20"
NULL_CACHE = DATA_DIR / "n2_null_cache"
PRIOR = DATA_DIR / "n2_cftd_r_mp20_lc.json"
OUT = DATA_DIR / "n2_disagreement_lc.json"
K = 50
BLOCKS = {"log_s": slice(0, 1), "shape": slice(1, 1 + K),
          "log_a_lat": slice(1 + K, 2 + K), "lat_shape": slice(2 + K, 2 + 2 * K),
          "gauss": slice(2 + 2 * K, 7 + 2 * K)}
SETS = ["clean_test", "xtalmet_adit", "xtalmet_cdvae", "xtalmet_chemeleon",
        "xtalmet_diffcsp", "xtalmet_diffcsppp", "xtalmet_mattergen",
        "corrupt_gaussian_noise_0.10", "corrupt_lattice_shear_0.10",
        "corrupt_sub_pettifor_1.00", "corrupt_sub_random_0.50",
        "corrupt_train_leak_1.00"]


def nn(a, b, metric, chunk=500):
    idx = np.empty(len(a), int)
    dist = np.empty(len(a))
    for i0 in range(0, len(a), chunk):
        c = cdist(a[i0:i0 + chunk], b, metric)
        idx[i0:i0 + chunk] = c.argmin(1)
        dist[i0:i0 + chunk] = c.min(1)
    return idx, dist


def block_split(x, y):
    """Per-block L-infinity distances and the name of the dominant block."""
    d = np.abs(x - y)
    per = np.stack([d[:, s].max(1) for s in BLOCKS.values()], 1)
    return per, np.array(list(BLOCKS))[per.argmax(1)]


def main() -> None:
    prior = json.load(open(PRIOR))
    norm = prior["id_norm_mean_calib_cost"]
    cal = prior["calibration_norm"]
    tau = {"gnn": cal["cftd_gnn_n"]["tau_mem"],
           "r": cal["cftd_r_exact_n"]["tau_mem"]}

    # training reference, same joint mask as b2_rescore (lc caches)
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
    keep_ids = list(ids[joint[pos]])
    G_tr, _ = stack(feats, keep_ids, "cftd_gnn")
    comp_tr = np.load(NULL_CACHE / "train.npz")["comp"][joint[pos]]

    out = {"tau_mem_norm": tau, "norm_mean_calib_cost":
           {"gnn": norm["gnn"], "r_exact": norm["r_exact"]},
           "blocks": list(BLOCKS), "n_train": int(len(F_tr)), "sets": {}}
    for name in SETS:
        gname = f"gen_{name}"
        if not (GAUSS_DIR / f"{gname}.npz").exists():
            gname = name
        d = np.load(CACHE / f"gen_{name}.npz")
        F_all, ok_r = append_gauss(d["rows"], d["ok"], gname)
        _, ok_x = load_rext(gname)
        gf = load_feat_parquet(FEATS_DIR / f"{name}.parquet")
        gids = [f"row{i}" for i in range(len(F_all))]
        _, ok_g = stack(gf, gids, "cftd_gnn")
        _, ok_m = stack(gf, gids, "mace_proj128")
        keep = ok_r & ok_g & ok_m & ok_x
        order = np.where(keep)[0]
        G = np.stack([np.asarray(gf[gids[i]]["cftd_gnn"]) for i in order])
        F = F_all[keep]
        comp = np.load(NULL_CACHE / f"{name}.npz")["comp"][keep]

        ig, dg = nn(G, G_tr, "euclidean")
        ir, dr = nn(F, F_tr, "chebyshev")
        dg_n, dr_n = dg / norm["gnn"], dr / norm["r_exact"]
        mg, mr = dg_n <= tau["gnn"], dr_n <= tau["r"]
        same_nn = ig == ir
        # R distance to the GNN-chosen partner, split by block
        per_g, dom_g = block_split(F, F_tr[ig])
        _, dom_r = block_split(F, F_tr[ir])
        same_comp_g = np.abs(comp - comp_tr[ig]).max(1) < 1e-9
        same_comp_r = np.abs(comp - comp_tr[ir]).max(1) < 1e-9

        def dom_counts(mask, dom):
            return {b: int((dom[mask] == b).sum()) for b in BLOCKS}

        gnn_only = mg & ~mr
        r_only = mr & ~mg
        res = {
            "n": int(len(F)),
            "spearman_nn_dist": float(spearmanr(dg_n, dr_n).statistic),
            "same_nn_frac": float(same_nn.mean()),
            "mem_both": int((mg & mr).sum()), "mem_gnn_only": int(gnn_only.sum()),
            "mem_r_only": int(r_only.sum()), "mem_neither": int((~mg & ~mr).sum()),
            "median_nn_norm": {"gnn": float(np.median(dg_n)), "r": float(np.median(dr_n))},
            "gnn_only": {
                "dominant_block_R_to_gnn_partner": dom_counts(gnn_only, dom_g),
                "same_comp_as_gnn_partner": int(same_comp_g[gnn_only].sum()),
                "median_R_to_gnn_partner_norm":
                    float(np.median(per_g[gnn_only].max(1)) / norm["r_exact"])
                    if gnn_only.any() else None,
            },
            "r_only": {
                "dominant_block_R_to_r_partner": dom_counts(r_only, dom_r),
                "same_comp_as_r_partner": int(same_comp_r[r_only].sum()),
                "median_gnn_nn_norm": float(np.median(dg_n[r_only]))
                if r_only.any() else None,
            },
            "all": {
                "dominant_block_R_nn": dom_counts(np.ones(len(F), bool), dom_r),
                "same_comp_as_r_nn": int(same_comp_r.sum()),
                "same_comp_as_gnn_nn": int(same_comp_g.sum()),
            },
        }
        out["sets"][name] = res
        print(name, json.dumps(res), flush=True)
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1)
    print("Wrote", OUT)


if __name__ == "__main__":
    main()

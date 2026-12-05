"""N14 (NOVELTY_REFRAME_PLAN.md component D): TNovD and CFTD, as published (GNN identity
features), on the component-A/C sets, with per-structure contributions.

TNovD  reference: 20k MP-20 training subsample (data/features/n1_gnn/train_20000.parquet);
       cost Euclidean on the L2-normed GNN embedding; calibrations gnn_d29 and gnn_gold from
       data/n1_tnovd_r_mp20_lc.json.
CFTD   reference: 10k MP-20 training subsample (data/features/b2_mp20/train.parquet, rows
       filtered as in b2_newgens.py); identity cost GNN, quality cost MACE-MP-0b3 projection;
       channel-normalised calibration cftd_gnn_n from data/n2_cftd_r_mp20_lc.json.
Per structure i (n structures, OT plan pi): mem_i = n * sum_j pi_ij * M * (tau - c_ij)_+ and
qual_i likewise, so the set totals are the means of the per-structure values.

Sets: n14 controls; clean_test and xtalmet_<gen> (raw, all rows); n14_relaxed_<set> and the raw
rows with the same ids (raw_matched_<set>).
Run (novelty_env, CPU):  python b14_score.py [--sets name ...] --out n14_tnovd_cftd.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from b2_cftd_r import ALPHA, load_feat_parquet, stack  # noqa: E402
from ndutils.ot_metrics import ot_plan, pairwise_euclidean  # noqa: E402
from ndutils.paths import DATA_DIR  # noqa: E402
from ndutils.rfeatures import append_gauss, load_rext  # noqa: E402

FEATS = DATA_DIR / "features" / "b2_mp20"
CONTROLS = ["n14_train_iso", "n14_train_super", "n14_train_noise_0.01",
            "n14_train_noise_0.03", "n14_train_noise_0.10"]
RAW = ["clean_test"] + [f"xtalmet_{g}" for g in
                        ["mattergen", "diffcsp", "diffcsppp", "cdvae", "adit", "chemeleon"]]
RELAXED = {"clean_test": "n14_relaxed_test",
           **{f"xtalmet_{g}": f"n14_relaxed_gen_{g}" for g in
              ["mattergen", "diffcsp", "diffcsppp", "cdvae", "adit", "chemeleon"]}}


def cftd_reference():
    """Training rows and normalisation exactly as b2_newgens.py."""
    d = np.load(DATA_DIR / "n1_cache" / "mp20_k50_w0.5_lc" / "train_10000.npz")
    ok_fr = d["ok"]
    _, ok_f = append_gauss(d["rows"], ok_fr, "train_10000")
    _, ok_x = load_rext("train_10000")
    feats = load_feat_parquet(FEATS / "train.parquet")
    pos = np.where(ok_fr)[0]
    ids = np.array([f"row{i}" for i in range(len(pos))])
    _, okg = stack(feats, list(ids), "cftd_gnn")
    _, okm = stack(feats, list(ids), "mace_proj128")
    joint = ok_f & ok_x
    joint[pos] &= okg & okm
    kid = list(ids[joint[pos]])
    G, _ = stack(feats, kid, "cftd_gnn")
    M, _ = stack(feats, kid, "mace_proj128")
    return G, M


def per_structure(cost, pi, tau, weight, above):
    gap = np.maximum(cost - tau, 0.0) if above else np.maximum(tau - cost, 0.0)
    return len(cost) * (pi * gap).sum(1) * weight


def load_set(name, ids=None):
    df = pd.read_parquet(FEATS / f"{name}.parquet")
    if ids is not None:
        df = df.set_index("material_id").loc[ids].reset_index()
    G = np.vstack(df["cftd_gnn"])
    M = np.vstack(df["mace_proj128"])
    ok = np.isfinite(G).all(1) & np.isfinite(M).all(1)
    return df["material_id"].astype(str).to_numpy()[ok], G[ok], M[ok]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="*", default=None)
    ap.add_argument("--out", default="n14_tnovd_cftd.json")
    args = ap.parse_args()
    t0 = time.time()
    cal_t = json.load(open(DATA_DIR / "n1_tnovd_r_mp20_lc.json"))["calibration"]
    prior = json.load(open(DATA_DIR / "n2_cftd_r_mp20_lc.json"))
    norm, cal_c = prior["id_norm_mean_calib_cost"], prior["calibration_norm"]["cftd_gnn_n"]
    Gt = np.vstack(pd.read_parquet(DATA_DIR / "features" / "n1_gnn" / "train_20000.parquet")["cftd_gnn"])
    Gt = Gt[np.isfinite(Gt).all(1)]
    Gc, Mc = cftd_reference()
    mace_scale = float(np.linalg.norm(Mc, axis=1).mean())
    print(f"[ref] TNovD {Gt.shape}, CFTD {Gc.shape} ({time.time()-t0:.0f}s)", flush=True)

    jobs = [(n, n, None) for n in CONTROLS + RAW]
    for raw, rel in RELAXED.items():
        if (FEATS / f"{rel}.parquet").exists():
            rel_ids = pd.read_parquet(FEATS / f"{rel}.parquet", columns=["material_id"])["material_id"]
            jobs += [(rel, rel, None), (f"raw_matched_{rel[len('n14_relaxed_'):]}", raw, list(rel_ids))]
    if args.sets:
        jobs = [j for j in jobs if j[0] in args.sets]
    out = {"protocol": {"tnovd": {"ref": "n1_gnn/train_20000", "gnn_d29": cal_t["gnn_d29"],
                                  "gnn_gold": cal_t["gnn_gold"]},
                        "cftd": {"ref": "b2_mp20/train (b2_newgens rows)", "norm": norm,
                                 "cal": cal_c, "mace_scale": mace_scale, "alpha": ALPHA}},
           "sets": {}}
    for label, name, ids in jobs:
        if not (FEATS / f"{name}.parquet").exists():
            print(f"[skip] {label}: no {name}.parquet", flush=True)
            continue
        mid, G, M = load_set(name, ids)
        rec = {"n": int(len(mid)), "ids": mid.tolist()}
        c = pairwise_euclidean(G, Gt)
        pi = ot_plan(c)
        for v in ("gnn_d29", "gnn_gold"):
            tau, m = cal_t[v]
            q = per_structure(c, pi, tau, 1.0, True)
            me = per_structure(c, pi, tau, m, False)
            rec[f"tnovd_{v}"] = {"total": float(q.mean() + me.mean()), "qual": float(q.mean()),
                                 "mem": float(me.mean()), "qual_i": q.tolist(), "mem_i": me.tolist()}
        del c, pi
        cid = pairwise_euclidean(G, Gc) / norm["gnn"]
        cq = pairwise_euclidean(M, Mc) / mace_scale / norm["qual"]
        pi = ot_plan(ALPHA * cid + (1.0 - ALPHA) * cq)
        mem_mask = cid <= cal_c["tau_mem"]
        q = len(cid) * (pi * (cq - cal_c["tau_qual"]) * ((cq > cal_c["tau_qual"]) & ~mem_mask)).sum(1)
        me = len(cid) * (pi * (cal_c["tau_mem"] - cid) * mem_mask).sum(1) * cal_c["m"]
        rec["cftd_gnn_n"] = {"total": float(q.mean() + me.mean()), "qual": float(q.mean()),
                             "mem": float(me.mean()), "qual_i": q.tolist(), "mem_i": me.tolist()}
        out["sets"][label] = rec
        print(f"[{label}] n={rec['n']} TNovD d29 {rec['tnovd_gnn_d29']['total']:.3f} "
              f"(mem {rec['tnovd_gnn_d29']['mem']:.3f}) gold {rec['tnovd_gnn_gold']['total']:.3f} "
              f"(mem {rec['tnovd_gnn_gold']['mem']:.3f}) | CFTD {rec['cftd_gnn_n']['total']:.3f} "
              f"(mem {rec['cftd_gnn_n']['mem']:.3f}, qual {rec['cftd_gnn_n']['qual']:.3f}) "
              f"({time.time()-t0:.0f}s)", flush=True)
    fp = DATA_DIR / args.out
    if fp.exists():
        raise FileExistsError(fp)
    fp.write_text(json.dumps(out))
    print(f"wrote {fp} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()

"""Summary of the per-pair M1 pickles midpoint/m1/pairs/<kind>_<pair>.pkl (first M1 implementation; the per-pair
driver that wrote them was later replaced by another m1_paths.py in this directory, so the pickles' format is
documented here).

Pickle keys: pair (L2 pair row), chosen / alts / supercell (correspondence summaries: stretch, rms_disp, m, S, M),
images {s: Structure dict} on common.S_GRID (chosen path: geodesic metric, same-size correspondence; substitution
pairs with virtual-crystal sites), vecs {s: R_ext}, img {s: n_cell, n_prim, min_dist, valid, lat_res, lat_res_rel,
sg_0.01, sg_0.05, sg_0.1}, endpoint {A, B: block_dev against the cached rows}, dev {t: block_dev of R_ext(morph(t))
against x_lin(t) = L2 cache row}, sstar {t: s_all, d_all, s_geolat, d_geolat}, alt_dev (alternatives and the
2x-supercell path at t: stretch, rms_disp, sg, n_prim, block_dev).

Outputs (midpoint/m1/): m1_images.csv, m1_dev.csv, m1_alt.csv, m1_summary.json.
Run (orb_env): python m1_pairs_summary.py
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as C  # noqa: E402

OUT = HERE / "m1"
SYMPRECS = (0.01, 0.05, 0.1)


def _cat(sg, a, b):
    if sg is None:
        return "none"
    if sg in (1, 2):
        return "P1/P-1"
    if sg in (a, b):
        return "endpoint SG"
    return "other common subgroup"


def _xlin(r, t):
    with h5py.File(C.L2 / "l2_cache.h5", "r") as f:
        return f["r_vector"][C.l2_row(r["pair"]["kind"], r["pair"]["pair"], t)].astype(float)


def _loo_ridge(X, Y, alpha=10.0):
    """Leave-one-pair-out R^2 of a ridge map from |x_B - x_A| (standardised) to the deviation block at t = 0.5."""
    n = len(X)
    pred = np.zeros_like(Y)
    for i in range(n):
        m = np.arange(n) != i
        Xm, Ym = X[m], Y[m]
        mx, my = Xm.mean(0), Ym.mean(0)
        Xc = Xm - mx
        W = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ (Ym - my))
        pred[i] = (X[i] - mx) @ W + my
    ss = ((Y - Y.mean(0)) ** 2).sum()
    return round(float(1 - ((Y - pred) ** 2).sum() / ss), 3) if ss > 1e-12 else None


def main():
    from scipy.stats import spearmanr
    rows_img, rows_dev, rows_alt, ends, Rs = [], [], [], [], {}
    for fp in sorted((OUT / "pairs").glob("*.pkl")):
        r = pickle.load(open(fp, "rb"))
        p = r["pair"]
        base = dict(kind=p["kind"], pair=p["pair"], N=p["N"], sg_A=p["sg_A"], sg_B=p["sg_B"], label=p["label"],
                    stretch=r["chosen"]["stretch"], rms_disp=r["chosen"]["rms_disp"],
                    sc_stretch=r["supercell"]["stretch"] if r["supercell"] else np.nan)
        for s, d in r["img"].items():
            rows_img.append(dict(base, s=s, **d))
        for t in C.TS:
            sgs = {sp: r["img"][t][f"sg_{sp}"] for sp in SYMPRECS}
            rows_dev.append(dict(base, t=t, **r["dev"][t], **r["sstar"][t],
                                 **{f"sg_{sp}": sgs[sp] for sp in SYMPRECS},
                                 cat_0p01=_cat(sgs[0.01], p["sg_A"], p["sg_B"]),
                                 cat_0p1=_cat(sgs[0.1], p["sg_A"], p["sg_B"]),
                                 n_prim=r["img"][t]["n_prim"], valid=r["img"][t]["valid"],
                                 min_dist=r["img"][t]["min_dist"], lat_res=r["img"][t]["lat_res"]))
        for a in r["alt_dev"]:
            rows_alt.append(dict(base, **a))
        ends.append(dict(kind=p["kind"], pair=p["pair"],
                         A=max(v for k, v in r["endpoint"]["A"].items() if k.startswith("linf")),
                         B=max(v for k, v in r["endpoint"]["B"].items() if k.startswith("linf"))))
        Rs[(p["kind"], p["pair"])] = r
    img, dev, alt, ends = map(pd.DataFrame, (rows_img, rows_dev, rows_alt, ends))
    img.to_csv(OUT / "m1_images.csv", index=False)
    dev.to_csv(OUT / "m1_dev.csv", index=False)
    alt.to_csv(OUT / "m1_alt.csv", index=False)
    linf = [c for c in dev.columns if c.startswith("linf_")]
    zc = [c for c in dev.columns if c.startswith("z_")]
    summ = {"n_pairs": int(len(ends)), "endpoint_max_linf": float(ends[["A", "B"]].max().max()),
            "endpoint_check_pass": bool((ends[["A", "B"]] < 1e-4).all().all())}
    summ["bain"] = json.load(open(OUT / "bain.json")) if (OUT / "bain.json").exists() else None
    summ["median_dev"] = {f"{k}|{t}": v for (k, t), v in
                          dev.groupby(["kind", "t"])[linf + zc].median().round(4).T.to_dict().items()}
    summ["median_dev_by_kind"] = dev.groupby("kind")[linf + zc].median().round(4).T.to_dict()
    pp = dev.drop_duplicates(["kind", "pair"])
    summ["stretch"] = {c: pp.groupby("kind")[c].describe().round(3).T.to_dict()
                       for c in ("stretch", "rms_disp", "sc_stretch")}
    summ["sg_category"] = {sp: dev.groupby("kind")[f"cat_{sp}"].value_counts().unstack(fill_value=0).to_dict("index")
                           for sp in ("0p01", "0p1")}
    inter = img[(img.s > 0) & (img.s < 1)]
    summ["interior_images"] = {
        "lattice_recovered": int(np.isfinite(inter.lat_res).sum()), "n": int(len(inter)),
        "lat_res_rel_max": float(inter.lat_res_rel.max()),
        "valid_frac_by_kind": inter.groupby("kind").valid.mean().round(3).to_dict(),
        "n_prim_differs_from_N": int((inter.n_prim != inter.N).sum())}
    summ["sstar"] = dev.groupby(["kind", "t"])[["s_all", "d_all", "s_geolat", "d_geolat", "z_all"]].median() \
        .round(3).reset_index().to_dict("records")
    if len(alt):
        best_alt = alt[alt.tag != "supercell"].groupby(["kind", "pair", "t"]).z_all.min()
        ch = dev.set_index(["kind", "pair", "t"]).z_all
        j = ch.to_frame("chosen").join(best_alt.rename("best_alt"), how="left")
        summ["alt_closer_frac"] = j.assign(c=j.best_alt < j.chosen).groupby(level=0).c.mean().round(3).to_dict()
        sc = alt[alt.tag == "supercell"].set_index(["kind", "pair", "t"])
        jj = ch.to_frame("chosen").join(sc[["z_all", "n_prim"]], how="inner")
        summ["supercell_vs_chosen_median_z_all"] = jj.groupby(level=0)[["chosen", "z_all"]].median().round(3).to_dict()
    sysd, sd = {}, C.rstd()
    for kind in ("substitution", "polymorph"):
        keys = [k for k in Rs if k[0] == kind]
        D = {t: np.array([(Rs[k]["vecs"][t] - _xlin(Rs[k], t)) / sd for k in keys]) for t in C.TS}
        U = np.array([np.abs(Rs[k]["vecs"][1.0] - Rs[k]["vecs"][0.0]) / sd for k in keys])
        out = {}
        for b, sl in C.BLOCKS.items():
            d5 = D[0.5][:, sl]
            tot = (d5 ** 2).sum()
            n25, n5, n75 = (np.linalg.norm(D[t][:, sl], axis=1) for t in C.TS)
            cos = [float(a @ c / (np.linalg.norm(a) * np.linalg.norm(c))) if np.linalg.norm(a) * np.linalg.norm(c) > 0
                   else np.nan for a, c in zip(D[0.25][:, sl], D[0.75][:, sl])]
            feats = {"endpoint_dist_block": np.linalg.norm(U[:, sl], axis=1),
                     "endpoint_dist_all": np.linalg.norm(U, axis=1),
                     "stretch": np.array([Rs[k]["chosen"]["stretch"] for k in keys]),
                     "rms_disp": np.array([Rs[k]["chosen"]["rms_disp"] for k in keys]),
                     "N": np.array([Rs[k]["pair"]["N"] for k in keys])}
            corr = {}
            for fn, fv in feats.items():
                rho = spearmanr(fv, n5)[0]
                corr[fn] = round(float(rho), 3) if np.isfinite(rho) else None
            out[b] = dict(median_norm_t05=round(float(np.median(n5)), 4),
                          mean_explained=round(float(1 - ((d5 - d5.mean(0)) ** 2).sum() / tot), 3) if tot > 1e-12 else None,
                          ratio_quarter_to_half=round(float(np.median((n25 + n75) / 2 / np.maximum(n5, 1e-12))), 3),
                          cos_quarter_vs_three_quarter=round(float(np.nanmedian(cos)), 3),
                          spearman_norm_vs=corr, loo_ridge_r2=_loo_ridge(U, d5))
        sysd[kind] = out
    summ["systematic"] = sysd
    json.dump(summ, open(OUT / "m1_summary.json", "w"), indent=1, default=str)
    print(json.dumps(summ, indent=1, default=str))


if __name__ == "__main__":
    main()

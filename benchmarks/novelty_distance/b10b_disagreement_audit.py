"""Light post-hoc audit of b10 (N9) outputs: rebuild candidate pairs from caches,
check alignment with cached SM codes, attribute R_eucl disagreements to blocks."""
import json, pickle, sys
from pathlib import Path
import numpy as np

ND = Path("/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance")
D = ND / "data"; C = D / "n9_cache"; G = D / "gen_sets" / "mp20"
K = 50
BLOCKS = {"log_s": slice(0, 1), "crys_shape": slice(1, K + 1), "log_alat": slice(K + 1, K + 2),
          "lat_shape": slice(K + 2, 2 * K + 2), "gauss": slice(2 * K + 2, 2 * K + 7)}

def load(p):
    o = pickle.load(open(p, "rb"))
    return o["structures"] if isinstance(o, dict) else o

train = load(G / "train.pkl")
t = np.load(C / "train_lc.npz"); tf, tok = t["rows"], t["ok"]
tform = [s.composition.reduced_formula for s in train]
tn = np.array([len(s) for s in train])
mu = np.nanmean(tf[tok], 0); sd = np.nanstd(tf[tok], 0) + 1e-12
tz = (tf - mu) / sd; tz[~tok] = np.nan
comp = {}
for i, f in enumerate(tform):
    if tok[i]:
        comp.setdefault(f, []).append(i)
out = {"n_train_pkl": len(train)}
for gen in ["adit", "cdvae", "chemeleon", "diffcsp", "mattergen", "diffcsppp"]:
    gs = load(G / f"xtalmet_{gen}.pkl")
    g = np.load(C / f"gen_{gen}_lc.npz"); gf, gok = g["rows"], g["ok"]
    res = json.load(open(D / f"n9_structurematcher_{gen}_lc.json"))
    pairs = []
    for gi in range(len(gs)):
        if not gok[gi]:
            continue
        f = gs[gi].composition.reduced_formula
        same = comp.get(f, [])
        pairs += [(gi, ti, True) for ti in same]
        z = (gf[gi] - mu) / sd
        dd = np.nansum((tz - z) ** 2, 1); dd[~tok] = np.inf
        for ti in np.argsort(dd)[:5]:
            if ti not in same:
                pairs.append((gi, int(ti), tform[ti] == f))
    gi = np.array([p[0] for p in pairs]); ti = np.array([p[1] for p in pairs])
    sf = np.array([p[2] for p in pairs])
    codes = {k: np.load(C / f"sm_{gen}_{k}.npy") for k in ["default", "loose", "tight"]}
    assert len(pairs) == res["n_pairs"] == len(codes["default"]), (gen, len(pairs))
    assert not (codes["default"][~sf] != 0).any()
    dz2 = (((gf[gi] - mu) / sd) - ((tf[ti] - mu) / sd)) ** 2
    r = np.sqrt(np.nansum(dz2, 1))
    tau = res["tau_star"]
    m = {k: v == 1 for k, v in codes.items()}
    pred = r <= tau
    cm = dict(tp=int((pred & m["default"]).sum()), fp=int((pred & ~m["default"]).sum()),
              fn=int((~pred & m["default"]).sum()), tn=int((~pred & ~m["default"]).sum()))
    assert cm == res["confusion_at_taustar"], (gen, cm)
    gn = np.array([len(gs[j]) for j in gi]); tnn = tn[ti]
    dlat = np.abs(gf[gi, K + 1] - tf[ti, K + 1])
    share = {b: np.nansum(dz2[:, s], 1) / np.maximum(np.nansum(dz2, 1), 1e-300) for b, s in BLOCKS.items()}
    dom = np.array(list(BLOCKS))[np.argmax(np.stack([share[b] for b in BLOCKS]), 0)]
    fp = pred & ~m["default"]; fn = ~pred & m["default"]; tp = pred & m["default"]
    def dom_counts(mask):
        return {b: int((dom[mask] == b).sum()) for b in BLOCKS}
    # integer index jumps in log a_lat: ln(m)/3, m = 2..8
    jump = np.zeros(len(r), bool)
    for mm in range(2, 9):
        jump |= np.abs(dlat - np.log(mm) / 3) < 0.01
    o = {"tau_star": tau, "n_pairs": len(pairs), "n_same_formula_pairs": int(sf.sum()),
         "sm_matches": {k: int(v.sum()) for k, v in m.items()},
         "fp_total": int(fp.sum()),
         "fp_diff_formula": int((fp & ~sf).sum()),
         "fp_same_formula": int((fp & sf).sum()),
         "fp_same_formula_loose_match": int((fp & sf & m["loose"]).sum()),
         "fn_total": int(fn.sum()),
         "fn_same_nsites": int((fn & (gn == tnn)).sum()),
         "fn_diff_nsites": int((fn & (gn != tnn)).sum()),
         "fn_tight_match": int((fn & m["tight"]).sum()),
         "fn_dom_block": dom_counts(fn), "fp_dom_block": dom_counts(fp),
         "fn_loglat_integer_jump": int((fn & jump).sum()),
         "fn_loglat_integer_jump_diff_nsites": int((fn & jump & (gn != tnn)).sum()),
         "tp_loglat_integer_jump": int((tp & jump).sum()),
         "fn_median_lat_share": float(np.median(share["log_alat"][fn] + share["lat_shape"][fn])) if fn.any() else None,
         "fn_median_r": float(np.median(r[fn])) if fn.any() else None,
         "fn_median_r_nolat": float(np.median(np.sqrt(np.nansum(dz2[fn][:, np.r_[0:K+1, 2*K+2:2*K+7]], 1)))) if fn.any() else None,
         "tp_median_r": float(np.median(r[tp])) if tp.any() else None,
         "sm_default_match_median_r": float(np.median(r[m["default"]])),
         "sm_default_match_median_r_nolat": float(np.median(np.sqrt(np.nansum(dz2[m["default"]][:, np.r_[0:K+1, 2*K+2:2*K+7]], 1)))),
         "sm_default_match_frac_jump": float(jump[m["default"]].mean()),
         }
    # structure-level novelty agreement (R at tau* vs SM default)
    ng = int(gok.sum())
    rm = np.zeros(len(gs), bool); sm = {k: np.zeros(len(gs), bool) for k in m}
    np.logical_or.at(rm, gi, pred)
    for k in m:
        np.logical_or.at(sm[k], gi, m[k])
    okm = gok
    for k in m:
        a, b = rm[okm], sm[k][okm]
        o[f"struct_agree_{k}"] = float((a == b).mean())
        o[f"struct_R_dup_SM_novel_{k}"] = int((a & ~b).sum())
        o[f"struct_R_novel_SM_dup_{k}"] = int((~a & b).sum())
    o["struct_sm_tol_flip_default_vs_tight"] = int((sm["default"][okm] != sm["tight"][okm]).sum())
    o["struct_sm_tol_flip_default_vs_loose"] = int((sm["default"][okm] != sm["loose"][okm]).sum())
    o["n_gen_ok"] = ng
    out[gen] = o
    print(gen, json.dumps(o), flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)

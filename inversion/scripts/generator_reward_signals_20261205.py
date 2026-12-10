"""Signals computable in R as candidate rewards for reward-guided generation (v6 discussion, 2026-12-05).

On the decoded flow samples (no new computation), tests whether quantities available before decoding or right after
decoding, without an energy calculation, predict the outcomes of the Table 5 criterion:
  before decoding  d_nn (sampled vector to nearest training vector, same N, standardised R_ext), ratio d_nn/d_nn_train
                   (d_nn_train = median of the same distance for test crystals), lat_residual (lattice recovery)
  after decoding   res_geo, res_chem (decoder residual of the decoded structure against the sampled vector)
Outcomes: valid and ordered decode (VO), stable (e_hull < 0.1 eV/atom after relaxation), novel (StructureMatcher,
MP-20 and Alex-MP-20 train), S.U.N. (union). Reported: ROC AUC with 2,000 bootstrap resamples (seed 0), and the
S.U.N. rate of the best fraction q of all sampled vectors ranked by a signal (undecoded rows last).
Sets: our Alex-MP-20 flow (flow_t0.4 + _s1, search) and our MP-20 flow at T = 0.6 (MP-20 decoder, search).
Usage (from xtaldist-dev/inversion): python scripts/generator_reward_signals_20261205.py
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
# 2026-12-10: RS_L3 (l3 directory, e.g. <run dir>/latent/l3) and RS_OUT override the defaults (lattice-recovery rerun)
RAW = Path(os.environ["RS_L3"]) if os.environ.get("RS_L3") else HERE.parent / "results" / "raw" / "latent" / "l3"
OUT = Path(os.environ["RS_OUT"]) if os.environ.get("RS_OUT") else HERE.parent / "results" / "20261201" / "generator_reward_signals.json"
rng = np.random.default_rng(0)


def frame(kind):
    parts = []
    if kind == "alex":
        sets, an, nov = ("flow_t0.4", "flow_t0.4_s1"), "l3_analysis_final_search.csv", RAW / "gen" / "ours"
        novf = lambda s: nov / f"{s}_search.csv"
    else:
        sets, an = ("flow_mp20_t0.6", "flow_mp20_t0.6_s1"), "l3_analysis_final_A_search.csv"
        novf = lambda s: RAW / "gen_mp20" / "ours" / f"{s}_A_search.csv"
    for s in sets:
        a = pd.read_csv(RAW / s / an).merge(pd.read_csv(novf(s)), on="row", how="left", validate="1:1")
        parts.append(a)
    a = pd.concat(parts, ignore_index=True)
    b = lambda c: a[c].fillna(False).astype(bool).to_numpy()
    eh = a["ehull_relaxed"].to_numpy(float)
    dec = b("decoded")
    a["o_vo"] = dec & b("valid") & b("ordered")
    a["o_stable"] = dec & (eh < 0.1)
    a["o_novel"] = dec & b("novel") & b("novel_mp20")
    a["o_sun"] = a["o_vo"] & (eh < 0.1) & b("unique") & b("novel") & b("novel_mp20")
    a["o_dec"] = dec
    a["s_ratio"] = a["d_nn"] / a["d_nn_train"]
    a["s_res"] = a["res_geo"] + a["res_chem"]
    return a


def auc_ci(y, score):
    ok = np.isfinite(score)
    y, score = y[ok], score[ok]
    if y.all() or not y.any():
        return None
    pt = roc_auc_score(y, score)
    bs = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        if y[i].all() or not y[i].any():
            continue
        bs.append(roc_auc_score(y[i], score[i]))
    return {"auc": float(pt), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], "n": int(len(y))}


def best_fraction(a, sig, sign, qs=(0.1, 0.25, 0.5, 0.75, 1.0)):
    """S.U.N. rate (and VO rate) among the best fraction q of ALL vectors ranked by sign*signal (lower is better);
    rows without the signal (not decoded) are ranked last."""
    v = sign * a[sig].to_numpy(float)
    v = np.where(np.isfinite(v), v, np.inf)
    order = np.argsort(v, kind="stable")
    out = {}
    for q in qs:
        k = int(round(q * len(a)))
        sel = order[:k]
        out[str(q)] = {"n": k, "sun_rate": float(a["o_sun"].to_numpy()[sel].mean()),
                       "vo_rate": float(a["o_vo"].to_numpy()[sel].mean())}
    return out


res = {"script": "inversion/scripts/generator_reward_signals_20261205.py", "bootstrap": {"B": 2000, "seed": 0}}
for kind in ("alex", "mp20_t0.6"):
    a = frame(kind)
    dec = a["o_dec"].to_numpy()
    r = {"n_samples": len(a), "rates": {o: float(a[o].mean()) for o in ("o_dec", "o_vo", "o_stable", "o_novel", "o_sun")}}
    # validity signals (lower residual = better): AUC of -signal, among decoded rows
    r["after_decoding"] = {}
    for sig in ("res_geo", "res_chem", "s_res"):
        s = -a[sig].to_numpy(float)
        r["after_decoding"][sig] = {o: auc_ci(a[o].to_numpy()[dec], s[dec]) for o in ("o_vo", "o_stable", "o_sun")}
        r["after_decoding"][sig]["best_fraction_all_vectors"] = best_fraction(a, sig, +1)
    # before decoding: lattice residual (lower = better) for decodability, over all vectors
    s = -a["lat_residual"].to_numpy(float)
    r["before_decoding"] = {"lat_residual": {o: auc_ci(a[o].to_numpy(), s) for o in ("o_dec", "o_vo", "o_sun")}}
    r["before_decoding"]["lat_residual"]["best_fraction_all_vectors"] = best_fraction(a, "lat_residual", +1)
    # novelty: larger distance to training before decoding -> novel after decoding (among decoded readable rows)
    rd = dec & a["novel_mp20"].notna().to_numpy()
    for sig in ("d_nn", "s_ratio"):
        r["before_decoding"][sig] = {"o_novel": auc_ci(a["o_novel"].to_numpy()[rd], a[sig].to_numpy(float)[rd])}
    q = pd.qcut(a.loc[rd, "s_ratio"], 4, labels=False)
    r["before_decoding"]["s_ratio"]["novel_rate_by_quartile"] = [float(a.loc[rd, "o_novel"][q == k].mean()) for k in range(4)]
    res[kind] = r
OUT.write_text(json.dumps(res, indent=1))
f = lambda d: "-" if d is None else f"{d['auc']:.2f} [{d['ci95'][0]:.2f},{d['ci95'][1]:.2f}]"
for kind in ("alex", "mp20_t0.6"):
    r = res[kind]
    print(f"== {kind}: n {r['n_samples']}, rates " + ", ".join(f"{k[2:]} {100*v:.1f}%" for k, v in r["rates"].items()))
    for sig, d in r["after_decoding"].items():
        bf = d["best_fraction_all_vectors"]
        print(f"  after  {sig:9s} AUC VO {f(d['o_vo'])}  stable {f(d['o_stable'])}  SUN {f(d['o_sun'])} | SUN in best "
              + " ".join(f"{int(100*float(q))}%:{100*v['sun_rate']:.1f}" for q, v in bf.items()))
    d = r["before_decoding"]["lat_residual"]
    print(f"  before lat_res   AUC decoded {f(d['o_dec'])}  VO {f(d['o_vo'])}  SUN {f(d['o_sun'])} | SUN in best "
          + " ".join(f"{int(100*float(q))}%:{100*v['sun_rate']:.1f}" for q, v in d["best_fraction_all_vectors"].items()))
    for sig in ("d_nn", "s_ratio"):
        print(f"  before {sig:9s} AUC novel {f(r['before_decoding'][sig]['o_novel'])}")
    print("  novel rate by s_ratio quartile:", [round(100 * x, 1) for x in r["before_decoding"]["s_ratio"]["novel_rate_by_quartile"]])
print("->", OUT)

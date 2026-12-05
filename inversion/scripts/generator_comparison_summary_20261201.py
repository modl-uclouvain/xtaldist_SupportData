"""Table 5 (v6). Per-sample rates of the six xtalmet generators and of our flow generator, into one JSON.

Design reports/v6/DESIGN_generators.md (critic review applies). Inputs
  <gen-dir>/<g>/g1_analysis.csv, counts.json   latent/g1_generators.py (build, score, unique, merge), g in GENS
  <gen-dir>/ours/<s>_<cfg>.csv                 latent/g1_generators.py ours (novel_mp20 of our decoded structures)
  <gen-dir>/relaxcheck.json, decision.json     latent/g1_generators.py relaxcheck, decide
  <l3-dir>/<s>/l3_analysis_final_<cfg>.csv      latent/l3_analyse.py, s = flow_t0.4, flow_t0.4_s1 (pooled)
  results/20261127/latent_sampling_summary_660.json   registered Alex-only rates of ours (asserted, CI reused)
A sample is a hit when it is valid, ordered, unique, new and has ehull_relaxed < 0.1 (l3_analyse.py; for ours also
decoded); rates divide by all evaluated samples (ours: all sampled vectors). Novelty references
  union  no match in Alex-MP-20 train nor in MP-20 train (Table 5)
  alex   no match in Alex-MP-20 train
  own    no match in the model's own training split (MP-20 train for the xtalmet models, Alex-MP-20 train for ours)
rate_<ref> is the raw rate, rate_bal[_<ref>] the unweighted mean of the per-N rates over N = 2..12 (rate_bal is
the union one). Bootstrap 10,000 resamples, numpy default_rng(0), percentile intervals. One draw of sample indices
per set (raw) and one per N stratum (N-balanced), in the order written to meta.bootstrap_order, shared by the three
references of a set; sets are resampled independently, so differences (ours minus generator) and ratios
(ours / generator) take the replicate-wise difference or ratio. A ratio is given only when the generator's lower
95% bound is above zero. Fractions throughout (multiply by 100 for %).
Additions of 2026-12-01 (drawn after all draws above; order in meta.bootstrap.order_added_20261201)
  <row>.conditional              hits / (decoded, valid, ordered samples), bootstrap over that subset, every row;
                                 generators also get conditional_hardened (identical: no disordered samples)
  flow_<cfg>.hardened.<sel>      site-hardened decodes (latent/site_harden.py, g1_generators.py harden..hmerge,
                                 <gen-dir>/hard/<sel>/), sel = residual (primary) or occupancy, with the same funnel,
                                 rates, N-balanced rates, by_N, conditional, and hardening counts by ambiguity
  flow_<cfg>.pure                --pure: decodes with eval_pipeline_pruned.py --pure_chemistry (primary variant)
  flow_<cfg>.solid_solution.<sel> --ss: solid-solution orderings (latent/site_solid_solution.py, <gen-dir>/ss/<sel>/),
                                 sel = residual (primary) or energy, with diversity of the hits
  --no-hard omits the hardened blocks (before job H4)
Usage (orb_env or xtaldist_env, CPU, under a minute)
  python inversion/scripts/generator_comparison_summary_20261201.py inversion/results/20261201/generator_comparison.json
  tests: --gen-dir ../xtaldist_inv/latent/l3/gen_test --test <out>
  after G3b: <out> --ten-k diffcsppp [...] uses <gen-dir>/<g>_10k (first and second 5,000 samples; out before --ten-k)
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
INV = Path(os.environ.get("XTALDIST_INV", REPO / "inversion" / "results" / "raw"))
GENS = ["mattergen", "diffcsp", "diffcsppp", "cdvae", "adit", "chemeleon"]
OURS = ["flow_t0.4", "flow_t0.4_s1"]
CFG = {"flow_search": "search", "flow_retr": "retr"}
REFS = ("union", "alex", "own")
NS = list(range(2, 13))
B = 10000
RNG = np.random.default_rng(0)
ORDER = []


def b(df, c):
    return df[c].fillna(False).astype(bool).to_numpy()


def ci(rep):
    return [float(np.percentile(rep, 2.5)), float(np.percentile(rep, 97.5))]


def draw(name, ind, N, order=ORDER):
    """Raw and per-N replicates of every indicator column in ind (dict ref -> bool array), one index draw each."""
    order.append(f"{name}:raw")
    n = len(N)
    idx = RNG.integers(0, n, (B, n), dtype=np.int32)
    raw = {k: v.astype(float)[idx].mean(1) for k, v in ind.items()}
    strata = {k: {} for k in ind}
    for m in NS:
        pos = np.flatnonzero(N == m)
        if not len(pos):
            continue
        order.append(f"{name}:N{m}")
        sel = pos[RNG.integers(0, len(pos), (B, len(pos)), dtype=np.int32)]
        for k, v in ind.items():
            strata[k][m] = v.astype(float)[sel].mean(1)
    return raw, strata


def rates(ind, N, raw, strata):
    o = {}
    for k, v in ind.items():
        o[f"rate_{k}"], o[f"rate_{k}_ci"] = float(v.mean()), ci(raw[k])
        cells = [m for m in NS if (N == m).any()]
        bal = "rate_bal" if k == "union" else f"rate_bal_{k}"
        o[bal] = float(np.mean([v[N == m].mean() for m in cells]))
        o[f"{bal}_ci"] = ci(np.mean([strata[k][m] for m in cells], axis=0))
    o["n_cells"] = int(len([m for m in NS if (N == m).any()]))
    return o


def by_n(ind, N):
    return {int(m): {"n": int((N == m).sum()), **{f"hits_{k}": int(v[N == m].sum()) for k, v in ind.items()},
                     "rate_union": float(ind["union"][N == m].mean()) if (N == m).any() else None}
            for m in NS}


def generator(gdir, g, test):
    df = pd.read_csv(gdir / "g1_analysis.csv")
    cnt = json.loads((gdir / "counts.json").read_text())
    assert len(df) == cnt["evaluated"] and df["idx"].is_unique, g
    assert test or cnt["stored_set"] >= 5000, (g, cnt["stored_set"])
    N = df["N"].to_numpy()
    assert ((N >= 2) & (N <= 12)).all()
    eh = df["ehull_relaxed"].to_numpy(float)
    core = b(df, "valid") & b(df, "ordered") & (eh < 0.1)
    nov = {"union": b(df, "novel") & b(df, "novel_mp20"), "alex": b(df, "novel"), "own": b(df, "novel_mp20")}
    uq = b(df, "unique")
    ind = {k: core & uq & v for k, v in nov.items()}
    for k, c in (("union", "hit_union"), ("alex", "hit_alex"), ("own", "hit_mp20")):  # same as merge stage
        assert (ind[k] == b(df, c)).all(), (g, k)
    n21 = df[df["n21_mp20_copy"].notna()]
    nuv = nov["union"] & uq & b(df, "valid")
    o = {"training": "MP-20", "own_reference": "MP-20 train", "set": gdir.name, "n_samples": len(df),
         "n_stored_set": cnt["stored_set"],
         "funnel": {"samples": len(df), "valid": int(b(df, "valid").sum()), "ordered": int(b(df, "ordered").sum()),
                    "valid_ordered": int((b(df, "valid") & b(df, "ordered")).sum()), "unique": int(uq.sum()),
                    "novel_alex": int(nov["alex"].sum()), "novel_own": int(nov["own"].sum()),
                    "novel_union": int(nov["union"].sum()), "ehull_below_0.1": int((eh < 0.1).sum()),
                    "hull_undefined": int(np.isnan(eh).sum()),
                    **{f"hits_{k}": int(v.sum()) for k, v in ind.items()},
                    "hits_lost_to_uniqueness_union": int((core & nov["union"] & ~uq).sum())},
         "valid_ordered_frac": float((b(df, "valid") & b(df, "ordered")).mean()),
         "new_own_frac": float(nov["own"].mean()), "new_alex_frac": float(nov["alex"].mean()),
         "new_union_frac": float(nov["union"].mean()),
         "ehull_median_new_unique_valid": float(np.nanmedian(eh[nuv])) if nuv.any() else None,
         "diagnostics": {"contains_Yb": int(df["formula"].str.contains(r"Yb(?![a-z])", regex=True).sum()),
                         "relax_error": int(df["relax_error"].notna().sum()),
                         "relax_not_converged": int((df["converged"].astype(str) != "True").sum()),
                         "sm_errors": int(df["sm_errors"].sum()),
                         "n21_rows": len(n21),
                         "n21_disagreements": int((n21["n21_mp20_copy"].astype(bool).to_numpy()
                                                   == b(df, "novel_mp20")[n21.index]).sum()),
                         "n_prim_lt_stored": cnt["n_prim_lt_stored"],
                         "n_prim_disagree_findprim": cnt["n_prim_disagree_findprim"],
                         "by_N_stored_cell": cnt["by_N_stored_cell"]}}
    sens = {"union_unique_block660": core & b(df, "unique_block660") & nov["union"],
            "union_novel_relaxed": core & uq & b(df, "novel_relaxed") & b(df, "novel_mp20_relaxed")}
    o["sensitivity"] = {f"rate_{k}": float(v.mean()) for k, v in sens.items()}
    ok = ~np.isnan(eh)
    o["sensitivity"]["rate_union_excl_hull_undefined"] = float(ind["union"][ok].mean())
    return o, ind, N, b(df, "valid") & b(df, "ordered")


def ours(l3, gen_dir, cfg, reg, hard=None, var="hard", decode="final"):
    """hard = selector: frames of latent/g1_generators.py hmerge (<gen_dir>/<var>/<selector>/, var hard or ss);
    decode = pure: decodes with --pure_chemistry (l3_analysis_pure_<cfg>.csv, ours/<s>_pure_<cfg>.csv)."""
    parts = []
    for s in OURS:
        if hard:
            a = pd.read_csv(gen_dir / var / hard / f"{s}_{cfg}.csv")
        else:
            a = pd.read_csv(l3 / s / f"l3_analysis_{decode}_{cfg}.csv")
            u = pd.read_csv(gen_dir / "ours" / (f"{s}_{cfg}.csv" if decode == "final" else f"{s}_{decode}_{cfg}.csv"))
            a = a.merge(u, on="row", how="left", validate="1:1")
        a["seed_set"] = s
        parts.append(a)
    a = pd.concat(parts, ignore_index=True)
    dec = b(a, "decoded")
    readable = dec & ~b(a, "unreadable")
    assert a.loc[readable, "novel_mp20"].notna().all(), f"ours {cfg}: novel_mp20 missing (run the ours stage in full)"
    assert (a.loc[readable, "formula_check"] == a.loc[readable, "formula"]).all(), f"ours {cfg}: row mismatch"
    eh = a["ehull_relaxed"].to_numpy(float)
    core = dec & b(a, "valid") & b(a, "ordered") & (eh < 0.1)
    uq = b(a, "unique")
    nov = {"union": b(a, "novel") & b(a, "novel_mp20"), "alex": b(a, "novel"), "own": b(a, "novel")}
    ind = {k: core & uq & v for k, v in nov.items()}
    r = reg["flow_t0.4+flow_t0.4_s1"][cfg]
    new = bool(hard) or decode != "final"
    assert len(a) == 1320 and (new or int(ind["alex"].sum()) == r["nuv_ordered_ehull_below_0.1"]), (cfg, int(ind["alex"].sum()))
    N = a["N"].to_numpy()
    nuv = nov["union"] & uq & b(a, "valid") & dec
    o = {"training": "Alex-MP-20", "own_reference": "Alex-MP-20 train", "set": "+".join(OURS), "cfg": cfg,
         "n_samples": len(a),
         "funnel": {"samples": len(a), "decoded": int(dec.sum()), "unreadable": int(b(a, "unreadable").sum()),
                    "valid": int((dec & b(a, "valid")).sum()), "ordered": int((dec & b(a, "ordered")).sum()),
                    "valid_ordered": int((dec & b(a, "valid") & b(a, "ordered")).sum()),
                    "unique": int((dec & uq).sum()), "novel_alex": int((dec & nov["alex"]).sum()),
                    "novel_own": int((dec & nov["own"]).sum()), "novel_union": int((dec & nov["union"]).sum()),
                    "ehull_below_0.1": int((eh < 0.1).sum()), "hull_undefined_decoded_ordered":
                        int((dec & b(a, "ordered") & np.isnan(eh)).sum()),
                    **{f"hits_{k}": int(v.sum()) for k, v in ind.items()},
                    "hits_lost_to_uniqueness_union": int((core & nov["union"] & ~uq).sum()),
                    "hits_alex_not_union": int((ind["alex"] & ~ind["union"]).sum())},
         "valid_ordered_frac": float((dec & b(a, "valid") & b(a, "ordered")).mean()),
         "new_own_frac": float((dec & nov["own"]).mean()), "new_alex_frac": float((dec & nov["alex"]).mean()),
         "new_union_frac": float((dec & nov["union"]).mean()),
         "ehull_median_new_unique_valid": float(np.nanmedian(eh[nuv])) if nuv.any() else None,
         "rate_alex_registered": r["per_vector_nuv_ordered_ehull_below_0.1"],
         "rate_alex_ci_registered": r["per_vector_ci95"],
         "diagnostics": {"sm_errors_mp20": int(a["sm_errors"].fillna(0).sum()),
                         "contains_Yb_decoded": int(a.loc[dec, "formula"].fillna("").str.contains(
                             r"Yb(?![a-z])", regex=True).sum())}}
    up = core & b(a, "unique_pooled") & nov["union"]
    o["sensitivity"] = {"rate_union_unique_pooled_1320": float(up.mean())}
    if new:
        for k in ("rate_alex_registered", "rate_alex_ci_registered"):
            del o[k]
    if hard:
        o["hardening"] = hardening(a, dec, ind)
    if var == "ss":
        dv = json.loads((gen_dir / var / hard / f"diversity_{cfg}.json").read_text())
        assert dv["all"]["hits"] == int(ind["union"].sum()), (cfg, hard, dv["all"]["hits"], int(ind["union"].sum()))
        hn = a["hard_natoms"].to_numpy(float)
        o["solid_solution"] = {"diversity": dv,
                               "n_orderings_median": float(np.nanmedian(a["hard_n_orderings"].to_numpy(float)))
                               if a["hard_n_orderings"].notna().any() else None,
                               "capped": int(b(a, "hard_capped").sum()),
                               "cell_multiple_d": {str(int(k)): int(v) for k, v in a["hard_d"].dropna().value_counts().items()},
                               "atoms_selected_hit_cells": {str(int(k)): int(v) for k, v in pd.Series(hn[ind["union"] & ~np.isnan(hn)]).value_counts().items()},
                               "ss_status": {str(k): int(v) for k, v in a["hard_ss_status"].dropna().value_counts().items()}}
    return o, ind, N, dec & b(a, "valid") & b(a, "ordered")


def hardening(a, dec, ind):
    """Counts of the site hardening and the hits of hardened rows, stratified by ambiguity."""
    h = (a["hard_status"] == "hardened").to_numpy()
    dis = dec & ~b(a, "ordered_raw")
    hu = ind["union"] & h
    nc = a["hard_n_candidates"].to_numpy(float)
    ws = a["hard_worst_site_max_occ"].to_numpy(float)
    wt = b(a, "hard_within_tol")
    strata = {"n_candidates_1": h & (nc == 1), "n_candidates_2_9": h & (nc >= 2) & (nc < 10),
              "n_candidates_ge10": h & (nc >= 10), "worst_site_lt_0.6": h & (ws < .6),
              "worst_site_0.6_0.8": h & (ws >= .6) & (ws < .8), "worst_site_ge_0.8": h & (ws >= .8),
              "within_tol": h & wt, "outside_tol": h & ~wt}
    return {"disordered_decoded": int(dis.sum()), "hardened": int(h.sum()),
            "failed": int((a["hard_status"] == "failed").sum()), "capped": int(b(a, "hard_capped").sum()),
            "within_tol": int((h & wt).sum()), "rounding_naive": int((h & b(a, "hard_rounding_naive")).sum()),
            "hardened_valid": int((h & b(a, "valid")).sum()),
            "hardened_ehull_below_0.1": int((h & (a["ehull_relaxed"].to_numpy(float) < .1)).sum()),
            **{f"hits_{k}_from_hardened": int((v & h).sum()) for k, v in ind.items()},
            "unique_changed_ordered_raw": int((dec & b(a, "ordered_raw") & (b(a, "unique") != b(a, "unique_raw"))).sum()),
            "same_structure_both_selectors": int((h & b(a, "same_as_other_selector")).sum()),
            "rate_union_hardened_within_tol_only": float((ind["union"] & ~(h & ~wt)).mean()),
            "by_ambiguity": {k: {"n": int(v.sum()), "hits_union": int((hu & v).sum()),
                                 "hit_frac_union": float((hu & v).sum() / v.sum()) if v.any() else None}
                             for k, v in strata.items()}}


def conditional(ind, mask, name, order):
    """Hits / (decoded, valid, ordered samples), bootstrap over that subset (one index draw, shared by references)."""
    order.append(f"{name}:conditional")
    pos = np.flatnonzero(mask)
    idx = pos[RNG.integers(0, len(pos), (B, len(pos)), dtype=np.int32)]
    o = {"denominator": "decoded, valid and ordered samples", "n": int(len(pos))}
    for k, v in ind.items():
        o[f"rate_{k}"], o[f"rate_{k}_ci"] = float(v[pos].mean()), ci(v.astype(float)[idx].mean(1))
    return o


def compare(oo, go, orep, grep, ostr, gstr, oN, gN):
    """Ours minus generator and ours / generator for every rate, replicate-wise."""
    out = {}
    for k in REFS:
        bal = "rate_bal" if k == "union" else f"rate_bal_{k}"
        cells = [m for m in NS if (gN == m).any() and (oN == m).any()]  # all 11 in the full sets
        cb = lambda o: np.mean([o["by_N"][m][f"hits_{k}"] / o["by_N"][m]["n"] for m in cells])
        for name, po, pg, ro, rg in ((f"rate_{k}", oo[f"rate_{k}"], go[f"rate_{k}"], orep[k], grep[k]),
                                     (bal, cb(oo), cb(go), np.mean([ostr[k][m] for m in cells], 0),
                                      np.mean([gstr[k][m] for m in cells], 0))):
            x = {"diff": po - pg, "diff_ci": ci(ro - rg)}
            if go[f"{name}_ci"][0] > 0:
                x.update(ratio=po / pg, ratio_ci=ci(ro / rg))
            else:
                x.update(ratio=None, ratio_ci=None, ratio_note="generator lower 95% bound is 0")
            out[name] = x
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--gen-dir", type=Path, default=INV / "latent" / "l3" / "gen")
    ap.add_argument("--l3-dir", type=Path, default=INV / "latent" / "l3")
    ap.add_argument("--registered", type=Path,
                    default=REPO / "inversion" / "results" / "20261127" / "latent_sampling_summary_660.json")
    ap.add_argument("--ten-k", nargs="*", default=[], choices=GENS)
    ap.add_argument("--test", action="store_true", help="limit-L test outputs: no relaxcheck, no set-size checks")
    ap.add_argument("--no-hard", action="store_true", help="without the site-hardened blocks (before job H4)")
    ap.add_argument("--pure", action="store_true", help="add flow_<cfg>.pure (decodes with --pure_chemistry)")
    ap.add_argument("--ss", action="store_true", help="add flow_<cfg>.solid_solution (solid-solution orderings)")
    a = ap.parse_args()
    reg = json.loads(a.registered.read_text())
    res, rep, cond = {}, {}, {}
    for e, cfg in CFG.items():
        o, ind, N, vo = ours(a.l3_dir, a.gen_dir, cfg, reg)
        raw, st = draw(e, ind, N)
        o.update(rates(ind, N, raw, st))
        o["by_N"] = by_n(ind, N)
        res[e], rep[e] = o, (raw, st, N)
        cond[e] = (ind, vo)
    for g in GENS:
        gd = a.gen_dir / (f"{g}_10k" if g in a.ten_k else g)
        o, ind, N, vo = generator(gd, g, a.test)
        cond[g] = (ind, vo)
        raw, st = draw(g, ind, N)
        o.update(rates(ind, N, raw, st))
        o["by_N"] = by_n(ind, N)
        for e in CFG:
            ro, so, oN = rep[e]
            o[f"vs_{e}"] = compare(res[e], o, ro, raw, so, st, oN, N)
        res[g], rep[g] = o, (raw, st, N)
    for e in CFG:  # ours post-stratified to each generator's N distribution (SI)
        _, so, oN = rep[e]
        ps = {}
        for g in GENS:
            gN = rep[g][2]
            w = {m: (gN == m).mean() for m in NS if (gN == m).any()}
            ps[g] = {k: {"rate": float(sum(w[m] * res[e]["by_N"][m][f"hits_{k}"] / res[e]["by_N"][m]["n"]
                                           for m in w)),
                         "ci": ci(sum(w[m] * so[k][m] for m in w))} for k in ("union", "alex")}
        res[e]["post_stratified"] = ps
    ru = {g: res[g]["rate_union"] for g in GENS}
    res["range_published"] = {"min": min(ru.values()), "max": max(ru.values()), "argmin": min(ru, key=ru.get),
                              "argmax": max(ru, key=ru.get)}
    # additions of 2026-12-01 (site hardening, conditional rates): drawn after every draw above, so the values above
    # are unchanged; their draw order is meta.bootstrap.order_added_20261201
    order2 = []

    def block(e, cfg, name, **kw):
        o, ind, N, vo = ours(a.l3_dir, a.gen_dir, cfg, reg, **kw)
        raw, st = draw(f"{e}:{name}", ind, N, order2)
        o.update(rates(ind, N, raw, st))
        o["by_N"] = by_n(ind, N)
        o["conditional"] = conditional(ind, vo, f"{e}:{name}", order2)
        return o
    if not a.no_hard:
        for e, cfg in CFG.items():
            res[e]["hardened"] = {"primary_selector": "residual"}
            for sel in ("residual", "occupancy"):
                res[e]["hardened"][sel] = block(e, cfg, f"hardened_{sel}", hard=sel)
    for k in [*CFG, *GENS]:
        ind, vo = cond[k]
        res[k]["conditional"] = conditional(ind, vo, k, order2)
        if k in GENS:  # no disordered samples: hardening leaves every structure unchanged
            assert res[k]["funnel"]["ordered"] == res[k]["n_samples"], k
            res[k]["conditional_hardened"] = dict(res[k]["conditional"], note="identical to conditional (all ordered)")
    # drawn after everything above, so the values written by job H5 do not change
    if a.pure:  # decodes with --pure_chemistry (primary variant)
        for e, cfg in CFG.items():
            res[e]["pure"] = block(e, cfg, "pure", decode="pure")
    if a.ss:  # solid-solution orderings of the raw mixed-site decodes (SI)
        for e, cfg in CFG.items():
            res[e]["solid_solution"] = {"primary_selector": "residual"}
            for sel in ("residual", "energy"):
                res[e]["solid_solution"][sel] = block(e, cfg, f"solid_solution_{sel}", hard=sel, var="ss")
    rc = a.gen_dir / "relaxcheck.json"
    if not a.test:
        assert rc.exists(), "relaxcheck.json missing (job G3)"
    res["relaxcheck"] = json.loads(rc.read_text()) if rc.exists() else None
    dj = a.gen_dir / "decision.json"
    res["decision"] = json.loads(dj.read_text()) if dj.exists() else None
    res["meta"] = {"script": "inversion/scripts/generator_comparison_summary_20261201.py", "test": a.test,
                   "gen_dir": str(a.gen_dir), "l3_dir": str(a.l3_dir), "registered": str(a.registered),
                   "ten_k": a.ten_k, "bootstrap": {"B": B, "seed": 0, "order": ORDER, "order_added_20261201": order2},
                   "fractions": "all rates and fractions are fractions of 1"}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))
    p = lambda x: f"{100 * x:5.1f}"
    print(f"{'set':12s} {'n':>5s} {'VO%':>5s} {'own%':>5s} | {'union':>5s} [ci]          | {'alex':>5s} {'own':>5s} | "
          f"{'bal':>5s} [ci]          | diff vs search [ci]")
    for k in [*CFG, *GENS]:
        o = res[k]
        d = o.get("vs_flow_search", {}).get("rate_union")
        print(f"{k:12s} {o['n_samples']:5d} {p(o['valid_ordered_frac'])} {p(o['new_own_frac'])} | {p(o['rate_union'])} "
              f"[{p(o['rate_union_ci'][0])},{p(o['rate_union_ci'][1])}] | {p(o['rate_alex'])} {p(o['rate_own'])} | "
              f"{p(o['rate_bal'])} [{p(o['rate_bal_ci'][0])},{p(o['rate_bal_ci'][1])}] | "
              + (f"{p(d['diff'])} [{p(d['diff_ci'][0])},{p(d['diff_ci'][1])}]" if d else ""))
    print("range_published", res["range_published"], "->", a.out)


if __name__ == "__main__":
    main()

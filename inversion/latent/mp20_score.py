"""v6 MP-20 stream: Table 5 rows of the flow generator trained on MP-20 train, and the A-vs-B pull diagnostics.

Sets (latent/l3/<s>/, written by r_flow.py sample from latent/flow/ckpt_mp20/best.pt, T = 0.4, seeds 0 and 1)
  flow_mp20_t0.4, flow_mp20_t0.4_s1   660 vectors each (N = 2..12, 60 per N), pooled to 1,320
Decoders ("variant" = <D>_<cfg>, cfg search or retr, run_staged.sh with --lattice_fixes --cell_check_either)
  A  n_sg / Wyckoff ranker / transport retrained on MP-20 train, retrieval index from MP-20 train only
  B  the existing Alex-MP-20 decoder and retrieval index (the decoder of the registered flow rows)
Inputs per set and variant: latent/results_<s>_final_<var>/ (decoded CIFs), latent/l3/<s>/l3_analysis_final_<var>.csv
(l3_analyse.py --nominal-parquet data/mp20/mp20_train.parquet; its `novel` is against Alex-MP-20 train).

Stages (run from xtaldist_inv with the run copy, orb_env, CPU)
  novelty --var V   novel_mp20 (StructureMatcher() against every same-formula MP-20 training structure, the functions
                    of g1_generators.py) and uniqueness over the pooled 1,320 -> latent/l3/gen_mp20/ours/<s>_<V>.csv
  rext --var V      R_ext (k = 50, same featuriser as the caches) of every decoded structure; standardised Euclidean
                    distance (Alex-MP-20 training mean and standard deviation, latent/flow/ckpt/best.pt) to the nearest
                    training vector with the same number of sites, in Alex-MP-20 train and in MP-20 train
                    -> latent/l3/gen_mp20/pull/<s>_<V>.csv
  summary OUT       adds the keys flow_mp20_<V>, mp20_pull_<cfg>, mp20_meta (+ --key-suffix) to the Table 5 JSON OUT
                    (inversion/results/20261201/generator_comparison.json). Rows are computed with the functions of
                    inversion/scripts/generator_comparison_summary_20261201.py (imported, not copied) and a separate
                    bootstrap stream (default_rng(20261201)), so the existing keys are not recomputed. The new JSON is
                    written next to OUT, every pre-existing key is checked to be unchanged, OUT is backed up to
                    OUT.bak_mp20_<time>, then replaced. A rerun replaces only keys of this script.
--sets s1 s2 scores other sample sets with the same layout (for instance rounded variants); --limit L for tests.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
INV = HERE.parent
sys.path[:0] = [str(HERE)]
SETS = ["flow_mp20_t0.4", "flow_mp20_t0.4_s1"]
VARS = ["A_search", "A_retr", "B_search", "B_retr"]
OUT = HERE / "l3" / "gen_mp20"
C = INV / "common" / "cache" / "{}_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5"
C_MP20 = INV / "cache" / "mp20_{}_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5"
REPO = Path(os.environ.get("XTALDIST_REPO", INV.parent / "xtaldist-dev"))


def vn(var, suf):
    """A_search + suffix _pure -> A_pure_search (decoder variant in file names)."""
    d, c = var.split("_")
    return f"{d}{suf}_{c}"


def decoded(sets, var, limit, suf=""):
    var = vn(var, suf)
    from l2_analyse import read_cif
    dec, meta = {}, {}
    for s in sets:
        m = pd.read_csv(HERE / "l3" / s / f"l3_analysis_final_{var}.csv")
        meta[s] = m.iloc[:limit] if limit else m
        res = HERE / f"results_{s}_final_{var}"
        cifs = {int(p.stem.split("_")[0][3:]): p for p in res.glob("*/cifs/row*_best.cif")}
        for i in meta[s]["row"]:
            if int(i) in cifs:
                try:
                    dec[(s, int(i))] = read_cif(cifs[int(i)])
                except Exception:  # unreadable CIF, invalid in l3_analyse.py
                    pass
    return dec, meta


# ---------------------------------------------------------------- novelty vs MP-20 train (as g1_generators.py ours)
def stage_novelty(a):
    from joblib import Parallel, delayed
    from g1_generators import mp20_by_formula, sm_novel, unique_group
    od = OUT / "ours"
    od.mkdir(parents=True, exist_ok=True)
    dec, meta = decoded(a.sets, a.var, a.limit, a.dec_suffix)
    bm = mp20_by_formula({x.composition.reduced_formula for x in dec.values()})
    keys = list(dec)
    nov = Parallel(n_jobs=a.n_jobs)(delayed(sm_novel)(dec[k], bm.get(dec[k].composition.reduced_formula, []))
                                    for k in keys)
    nov = dict(zip(keys, nov))
    order = [(s, int(i)) for s in a.sets for i in meta[s]["row"] if (s, int(i)) in dec]
    grp = defaultdict(list)
    for p, k in enumerate(order):
        grp[dec[k].composition.reduced_formula].append((p, dec[k]))
    res = Parallel(n_jobs=a.n_jobs, batch_size=1)(delayed(unique_group)(g) for g in grp.values())
    up = {order[p]: v[0] for x in res for p, v in x.items()}
    for s in a.sets:
        o = pd.DataFrame({"row": meta[s]["row"].astype(int)})
        o["formula_check"] = [dec[(s, i)].composition.reduced_formula if (s, i) in dec else None for i in o["row"]]
        o["novel_mp20"] = [nov[(s, i)][0] if (s, i) in dec else None for i in o["row"]]
        o["sm_errors"] = [nov[(s, i)][1] if (s, i) in dec else 0 for i in o["row"]]
        o["n_same_formula_mp20"] = [len(bm.get(dec[(s, i)].composition.reduced_formula, [])) if (s, i) in dec else 0
                                    for i in o["row"]]
        o["unique_pooled"] = [up.get((s, i)) for i in o["row"]]
        f = od / f"{s}_{vn(a.var, a.dec_suffix)}{a.tag}.csv"
        o.to_csv(f, index=False)
        print(f"{s} {a.var}: decoded readable {o['novel_mp20'].notna().sum()}, novel_mp20 "
              f"{int(o['novel_mp20'].fillna(False).astype(bool).sum())} -> {f}", flush=True)


# ---------------------------------------------------------------- R_ext distance to the nearest training vector
def _rext(s):
    import warnings
    warnings.filterwarnings("ignore")
    sys.path.insert(0, str(INV / "common"))
    from alexandria_dataset import compute_r_vector_and_components
    try:
        return compute_r_vector_and_components(s, element_dict=None, k=50, k_lat=50, embedding="mattervial_pca",
                                               embedding_composition="mattervial_nmf", pca_dim=40)[0]
    except Exception:
        return None


def _train(cache, parquet):
    import h5py
    with h5py.File(cache, "r") as f:
        x = f["r_vector"][:].astype(np.float32)
        n = f["count"][:].astype(np.int64)
    ids = pd.read_parquet(parquet, columns=["atomic_numbers", "material_id"])
    ids = ids[ids["atomic_numbers"].apply(len) >= 2]["material_id"].to_numpy()
    assert len(ids) == len(x), (cache, len(ids), len(x))
    ok = np.isfinite(x).all(1)
    return x[ok], n[ok], ids[ok]


def stage_rext(a):
    import torch
    from joblib import Parallel, delayed
    od = OUT / "pull"
    od.mkdir(parents=True, exist_ok=True)
    dec, meta = decoded(a.sets, a.var, a.limit, a.dec_suffix)
    keys = list(dec)
    t0 = time.time()
    vec = Parallel(n_jobs=a.n_jobs)(delayed(_rext)(dec[k]) for k in keys)
    print(f"{len(keys)} decoded structures featurised ({time.time() - t0:.0f}s), "
          f"{sum(v is None for v in vec)} failed", flush=True)
    st = torch.load(HERE / "flow" / "ckpt" / "best.pt", map_location="cpu", weights_only=False)
    mu, sd = st["mu"].astype(np.float32), st["sd"].astype(np.float32)
    refs = {"alex": _train(str(C).format("train"), INV / "data" / "alex_mp_20" / "train.parquet"),
            "mp20": _train(str(C_MP20).format("train"), INV / "data" / "mp20" / "mp20_train.parquet")}
    nq = np.array([len(dec[k]) for k in keys])
    good = np.array([v is not None for v in vec])
    Q = np.zeros((len(keys), len(mu)), np.float32)
    Q[good] = (np.stack([v for v in vec if v is not None]) - mu) / sd
    res = {}
    for name, (x, n, ids) in refs.items():
        Z = (x - mu) / sd
        d, nid = np.full(len(keys), np.nan), np.array([None] * len(keys), dtype=object)
        for N in np.unique(nq[good]):
            q, m = np.flatnonzero(good & (nq == N)), np.flatnonzero(n == N)
            if not len(m):
                continue
            dd = torch.cdist(torch.from_numpy(Q[q]), torch.from_numpy(Z[m]))
            v, j = dd.min(1)
            d[q], nid[q] = v.numpy(), ids[m[j.numpy()]]
        res[name] = (d, nid)
    pos = {k: p for p, k in enumerate(keys)}
    for s in a.sets:
        rows = meta[s]["row"].astype(int).tolist()
        o = pd.DataFrame({"row": rows})
        o["n_sites_decoded"] = [len(dec[(s, i)]) if (s, i) in dec else None for i in rows]
        o["rext_ok"] = [bool(good[pos[(s, i)]]) if (s, i) in dec else False for i in rows]
        for name, (d, nid) in res.items():
            o[f"d_nn_{name}"] = [d[pos[(s, i)]] if (s, i) in dec else np.nan for i in rows]
            o[f"nn_{name}_id"] = [nid[pos[(s, i)]] if (s, i) in dec else None for i in rows]
        f = od / f"{s}_{vn(a.var, a.dec_suffix)}{a.tag}.csv"
        o.to_csv(f, index=False)
        print(f"{s} {a.var}: median d_nn alex {np.nanmedian(o['d_nn_alex']):.3f} mp20 "
              f"{np.nanmedian(o['d_nn_mp20']):.3f} -> {f}", flush=True)


# ---------------------------------------------------------------- summary (Table 5 JSON additions)
def _summary_module():
    p = REPO / "inversion" / "scripts" / "generator_comparison_summary_20261201.py"
    spec = importlib.util.spec_from_file_location("g5summary", p)
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    return S


def _frame(sets, var, tag, suf=""):
    var = vn(var, suf)
    parts = []
    for s in sets:
        a = pd.read_csv(HERE / "l3" / s / f"l3_analysis_final_{var}.csv")
        u = pd.read_csv(OUT / "ours" / f"{s}_{var}{tag}.csv")
        a = a.merge(u, on="row", how="left", validate="1:1")
        pf = OUT / "pull" / f"{s}_{var}{tag}.csv"
        if pf.exists():
            a = a.merge(pd.read_csv(pf), on="row", how="left", validate="1:1")
        a["seed_set"] = s
        parts.append(a)
    return pd.concat(parts, ignore_index=True)


def _indicators(S, a, var, test):
    b = S.b
    dec = b(a, "decoded")
    readable = dec & ~b(a, "unreadable")
    assert a.loc[readable, "novel_mp20"].notna().all(), f"{var}: novel_mp20 missing (run the novelty stage)"
    assert (a.loc[readable, "formula_check"] == a.loc[readable, "formula"]).all(), f"{var}: row mismatch"
    assert test or len(a) == 660 * len(a["seed_set"].unique()), (var, len(a))
    eh = a["ehull_relaxed"].to_numpy(float)
    core = dec & b(a, "valid") & b(a, "ordered") & (eh < 0.1)
    uq = b(a, "unique")
    nov = {"union": b(a, "novel") & b(a, "novel_mp20"), "alex": b(a, "novel"), "own": b(a, "novel_mp20")}
    return dec, eh, core, uq, nov, {k: core & uq & v for k, v in nov.items()}


def mp20_row(S, a, var, test):
    b = S.b
    dec, eh, core, uq, nov, ind = _indicators(S, a, var, test)
    N = a["N"].to_numpy()
    nuv = nov["union"] & uq & b(a, "valid") & dec
    alexonly = dec & ~b(a, "novel") & b(a, "novel_mp20")  # copies of Alex-MP-20 training structures absent from MP-20 train
    o = {"training": "MP-20 (flow); decoder " + ("MP-20" if var.startswith("A") else "Alex-MP-20"),
         "own_reference": "MP-20 train", "set": "+".join(a["seed_set"].unique()), "cfg": var, "n_samples": len(a),
         "retrieval_index": None if var.endswith("search") else
         ("MP-20 train (retrieval_index_k50_mp20.pkl)" if var.startswith("A") else "Alex-MP-20 train"),
         "funnel": {"samples": len(a), "decoded": int(dec.sum()), "unreadable": int(b(a, "unreadable").sum()),
                    "valid": int((dec & b(a, "valid")).sum()), "ordered": int((dec & b(a, "ordered")).sum()),
                    "valid_ordered": int((dec & b(a, "valid") & b(a, "ordered")).sum()),
                    "unique": int((dec & uq).sum()), "novel_alex": int((dec & nov["alex"]).sum()),
                    "novel_own": int((dec & nov["own"]).sum()), "novel_union": int((dec & nov["union"]).sum()),
                    "copies_alex_train_not_mp20_train": int(alexonly.sum()),
                    "ehull_below_0.1": int((eh < 0.1).sum()),
                    "hull_undefined_decoded_ordered": int((dec & b(a, "ordered") & np.isnan(eh)).sum()),
                    **{f"hits_{k}": int(v.sum()) for k, v in ind.items()},
                    "hits_lost_to_uniqueness_union": int((core & nov["union"] & ~uq).sum())},
         "valid_ordered_frac": float((dec & b(a, "valid") & b(a, "ordered")).mean()),
         "new_own_frac": float((dec & nov["own"]).mean()), "new_alex_frac": float((dec & nov["alex"]).mean()),
         "new_union_frac": float((dec & nov["union"]).mean()),
         "ehull_median_new_unique_valid": float(np.nanmedian(eh[nuv])) if nuv.any() else None,
         "diagnostics": {"sm_errors_mp20": int(a["sm_errors"].fillna(0).sum()),
                         "contains_Yb_decoded": int(a.loc[dec, "formula"].fillna("").str.contains(
                             r"Yb(?![a-z])", regex=True).sum())}}
    o["sensitivity"] = {"rate_union_unique_pooled": float((core & b(a, "unique_pooled") & nov["union"]).mean())}
    return o, ind, N


def pull(S, A, B, rng, test):
    """B minus A on the same sampled vectors (paired bootstrap: one index draw applied to both)."""
    b = S.b
    assert (A["seed_set"].to_numpy() == B["seed_set"].to_numpy()).all() and (A["row"].to_numpy() == B["row"].to_numpy()).all()
    q = {}
    for name, f in (("A", A), ("B", B)):
        dec, eh, core, uq, nov, ind = _indicators(S, f, "pull", test)
        q[name] = {"decoded": dec, "valid_ordered": dec & b(f, "valid") & b(f, "ordered"),
                   "new_alex": dec & nov["alex"], "new_own_mp20": dec & nov["own"], "new_union": dec & nov["union"],
                   "copy_alex_train_not_mp20_train": dec & ~nov["alex"] & nov["own"],
                   "copy_mp20_train": dec & ~nov["own"],
                   "match_nominal": dec & b(f, "match_nominal"),
                   **{f"hit_{k}": v for k, v in ind.items()}}
    n = len(A)
    idx = rng.integers(0, n, (S.B, n), dtype=np.int32)
    out = {"n_vectors": n, "note": "fractions of all sampled vectors; diff = B - A, paired bootstrap 95% interval"}
    for k in q["A"]:
        va, vb = q["A"][k].astype(float), q["B"][k].astype(float)
        out[k] = {"A": float(va.mean()), "B": float(vb.mean()), "diff": float(vb.mean() - va.mean()),
                  "diff_ci": S.ci(vb[idx].mean(1) - va[idx].mean(1)),
                  "both": int((q["A"][k] & q["B"][k]).sum()), "A_only": int((q["A"][k] & ~q["B"][k]).sum()),
                  "B_only": int((~q["A"][k] & q["B"][k]).sum())}
    if "d_nn_alex" in A and "d_nn_alex" in B:
        both = (A["rext_ok"].fillna(False).astype(bool) & B["rext_ok"].fillna(False).astype(bool)).to_numpy()
        d = {"n_decoded_both": int(both.sum()),
             "metric": "Euclidean on R_ext standardised by the Alex-MP-20 training mean and std, same site count"}
        for ref in ("alex", "mp20"):
            xa, xb = A[f"d_nn_{ref}"].to_numpy(float)[both], B[f"d_nn_{ref}"].to_numpy(float)[both]
            dd = xb - xa
            bi = rng.integers(0, len(dd), (S.B, len(dd)), dtype=np.int32) if len(dd) else None
            d[ref] = {"median_A": float(np.nanmedian(xa)) if len(xa) else None,
                      "median_B": float(np.nanmedian(xb)) if len(xb) else None,
                      "median_paired_diff": float(np.nanmedian(dd)) if len(dd) else None,
                      "median_paired_diff_ci": S.ci(np.nanmedian(dd[bi], axis=1)) if len(dd) else None,
                      "frac_B_closer": float(np.mean(dd < 0)) if len(dd) else None}
        for name, f in (("A", A), ("B", B)):  # nearest Alex-MP-20 training vector is a Materials Project entry
            ids = f.loc[both, "nn_alex_id"].astype(str)
            d[f"nn_alex_is_mp_id_frac_{name}"] = float(ids.str.startswith("mp-").mean()) if both.any() else None
        out["rext_distance"] = d
    return out


def stage_summary(a):
    S = _summary_module()
    S.RNG = np.random.default_rng(20261201)  # separate stream; the existing keys are not recomputed
    rng = np.random.default_rng(20261202)
    # 2026-12-10: GC_REGISTERED overrides the registered latent-sampling summary (lattice-recovery rerun)
    reg = json.loads(Path(os.environ.get("GC_REGISTERED", REPO / "inversion" / "results" / "20261127" / "latent_sampling_summary_660.json")).read_text())
    old = json.loads(a.out.read_text()) if a.out.exists() else {}
    gen_dir = Path(a.gen_dir) if a.gen_dir else S.INV / "latent" / "l3" / "gen"
    l3_dir = Path(a.l3_dir) if a.l3_dir else S.INV / "latent" / "l3"
    gens = {}
    for g in S.GENS:  # indicators are deterministic; replicates come from this script's stream
        o, ind, N = S.generator(gen_dir / g, g, a.test)[:3]  # later versions also return the valid-ordered mask
        raw, st = S.draw(g, ind, N)
        o.update(S.rates(ind, N, raw, st))
        o["by_N"] = S.by_n(ind, N)
        gens[g] = (o, raw, st, N)
    alexflow = {}
    for cfg in ("search", "retr"):
        o, ind, N = S.ours(l3_dir, gen_dir, cfg, reg)[:3]
        raw, st = S.draw(f"flow_{cfg}", ind, N)
        o.update(S.rates(ind, N, raw, st))
        o["by_N"] = S.by_n(ind, N)
        alexflow[cfg] = (o, raw, st, N)
    new, frames = {}, {}
    for var in VARS:
        f = _frame(a.sets, var, a.tag, a.dec_suffix)
        frames[var] = f
        o, ind, N = mp20_row(S, f, var, a.test)
        raw, st = S.draw(f"flow_mp20_{var}", ind, N)
        o.update(S.rates(ind, N, raw, st))
        o["by_N"] = S.by_n(ind, N)
        if hasattr(S, "conditional"):  # hits / decoded valid ordered samples, as for the other rows (2026-12-01)
            vo = S.b(f, "decoded") & S.b(f, "valid") & S.b(f, "ordered")
            o["conditional_valid_ordered"] = S.conditional(ind, vo, f"flow_mp20_{var}", S.ORDER)
        for g, (go, graw, gst, gN) in gens.items():
            o[f"vs_{g}"] = S.compare(o, go, raw, graw, st, gst, N, gN)  # this row minus generator
        cfg = var.split("_")[1]
        ao, araw, ast, aN = alexflow[cfg]
        o[f"vs_flow_{cfg}"] = S.compare(o, ao, raw, araw, st, ast, N, aN)  # minus the Alex-MP-20 flow row
        new[f"flow_mp20_{var}{a.key_suffix}"] = o
    for cfg in ("search", "retr"):
        new[f"mp20_pull_{cfg}{a.key_suffix}"] = pull(S, frames[f"A_{cfg}"], frames[f"B_{cfg}"], rng, a.test)
    new[f"mp20_meta{a.key_suffix}"] = {"script": "inversion/latent/mp20_score.py", "sets": a.sets, "tag": a.tag, "test": a.test,
                        "dec_suffix": a.dec_suffix,
                        "bootstrap": {"B": S.B, "rows_seed": 20261201, "pull_seed": 20261202,
                                      "order": S.ORDER},
                        "design": "reports/v6/STATUS_mp20.md"}
    merged = dict(old)  # keys of this script and suffix are replaced on a rerun, all others kept as they are
    merged.update(new)
    tmp = a.out.with_name(a.out.name + ".mp20_tmp")
    tmp.write_text(json.dumps(merged, indent=1))
    chk = json.loads(tmp.read_text())
    for k, v in old.items():
        if k not in new:
            assert chk[k] == v, f"pre-existing key {k} changed"
    if a.out.exists():
        shutil.copy2(a.out, a.out.with_name(a.out.name + time.strftime(".bak_mp20_%Y%m%d_%H%M%S")))
    tmp.replace(a.out)
    p = lambda x: f"{100 * x:5.1f}"
    for k, o in new.items():
        if k.startswith("flow_mp20_"):
            cfg = k[len("flow_mp20_"):-len(a.key_suffix) or None].split("_")[1]
            print(f"{k:22s} n {o['n_samples']} VO {p(o['valid_ordered_frac'])} | union {p(o['rate_union'])} "
                  f"[{p(o['rate_union_ci'][0])},{p(o['rate_union_ci'][1])}] alex {p(o['rate_alex'])} "
                  f"own {p(o['rate_own'])} bal {p(o['rate_bal'])} | minus Alex flow "
                  f"{p(o['vs_flow_' + cfg]['rate_union']['diff'])}")
    for cfg in ("search", "retr"):
        pp = new[f"mp20_pull_{cfg}{a.key_suffix}"]
        print(f"pull {cfg}: " + ", ".join(f"{k} A {p(pp[k]['A'])} B {p(pp[k]['B'])}" for k in
                                         ("new_alex", "copy_alex_train_not_mp20_train", "hit_union")))
    print(f"{len(new)} keys written; {len([k for k in old if k not in new])} other keys unchanged -> {a.out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["novelty", "rext", "summary"])
    ap.add_argument("out", nargs="?", type=Path, help="summary: Table 5 JSON")
    ap.add_argument("--var", choices=VARS)
    ap.add_argument("--sets", nargs="+", default=SETS)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--tag", default="", help="suffix of the ours/pull files (tests)")
    ap.add_argument("--gen-dir")
    ap.add_argument("--l3-dir")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--dec-suffix", default="", help="decoder variant in file names: results_<s>_final_<D><suffix>_<cfg>")
    ap.add_argument("--key-suffix", default="", help="summary: suffix of the JSON keys (e.g. _rounded for other --sets)")
    ap.add_argument("--n-jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    a = ap.parse_args()
    if a.stage in ("novelty", "rext"):
        assert a.var, "--var required"
        assert not a.limit or a.tag, "--limit needs a test --tag"
        (stage_novelty if a.stage == "novelty" else stage_rext)(a)
    else:
        assert a.out, "summary needs the output JSON"
        stage_summary(a)


if __name__ == "__main__":
    main()

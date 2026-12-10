"""Site hardening / solid-solution orderings of the flow sets, restricted to the rows rerun with the revised lattice
recovery (2026-12-09, flow overlay). Produces the inputs of g1_generators.py hmerge (run unchanged afterwards):

  prep  (CPU)  cand/<s>_<cfg>_XXX.pkl: the original candidate records (xtaldist_inv/latent/l3/gen/<variant>/cand) for
               every unchanged row; for the changed rows, the worker of g1_generators.stage_harden (_harden_rows or
               _ss_rows) on the merged decode, with res_decoder from the merged records. Chunk = row // HCHUNK, as
               stage_harden. Then pool.pkl (g1_generators.hard_pool) and score/chunk_000.csv: the original score of
               every pool structure already in the original pool (exact identity, g1_generators.skey), score_one for
               the others.
  relax (GPU)  relax/chunk_00000.pkl: the original relaxation of every pool structure already in the original pool,
               l3_analyse.relax for the others.
Usage (overlay root, orb_env): python latent/seed_hard.py prep|relax --variant hard|ss [--n-jobs J]
"""
import argparse
import glob
import json
import pickle
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import g1_generators as G  # noqa: E402

ORIG = HERE.parent.parent.parent / "latent" / "l3" / "gen"  # xtaldist_inv/latent/l3/gen (original run)
assert ORIG.is_dir() and not str(ORIG).startswith(str(HERE)), ORIG
LF = HERE.parent.parent / "flow"


def orig_pool(variant):
    pool, _ = pickle.load(open(ORIG / variant / "pool.pkl", "rb"))
    return {G.skey(s): k for k, s in enumerate(pool)}


def prep(a):
    from joblib import Parallel, delayed
    worker = G._ss_rows if a.variant == "ss" else G._harden_rows
    hd = G.hard_dir("", a.variant)
    (hd / "cand").mkdir(parents=True, exist_ok=True)
    stats = {}
    for cfg in ("search", "retr"):
        for s in G.OURS:
            changed = set(json.load(open(LF / s / "rows" / "rerun_rows.json"))["changed"])
            old = {}
            for f in sorted((ORIG / a.variant / "cand").glob(f"{s}_{cfg}_[0-9][0-9][0-9].pkl")):
                old.update(pickle.load(open(f, "rb")))
            res = HERE / f"results_{s}_final_{cfg}"
            recs = {}
            for f in res.glob("*/records.jsonl"):
                for line in open(f):
                    r = json.loads(line)
                    recs[r["row"]] = r
            cifs = {int(p.stem.split("_")[0][3:]): p for p in res.glob("*/cifs/row*_best.cif")}
            with h5py.File(HERE / "l3" / s / "l3_cache.h5", "r") as f:
                rv = f["r_vector"][:].astype(np.float32)
            items = []
            for i in sorted(changed):
                if i in cifs:
                    try:
                        items.append((i, G.read_cif(cifs[i])))
                    except Exception:
                        pass
            tgt = {i: rv[i, 1 + G.K_AMD:1 + 2 * G.K_AMD] for i, _ in items}
            parts = [items[k::a.n_jobs] for k in range(a.n_jobs)]
            out = dict(x for r in Parallel(n_jobs=a.n_jobs)(delayed(worker)(p, tgt) for p in parts if p) for x in r)
            for i, st in items:
                if st.is_ordered:
                    assert out[i]["info"]["status"] == "ordered"
                out[i]["res_decoder"] = recs.get(i, {}).get("best_recon_chem")
            merged = {i: r for i, r in old.items() if i not in changed}
            merged.update(out)
            for c in sorted({i // G.HCHUNK for i in merged}):
                part = {i: r for i, r in merged.items() if i // G.HCHUNK == c}
                pickle.dump(part, open(hd / "cand" / f"{s}_{cfg}_{c:03d}.pkl", "wb"))
            stats[f"{s}_{cfg}"] = {"kept": len(merged) - len(out), "recomputed": len(out),
                                   "hardened_recomputed": sum(r["info"]["status"] == "hardened" for r in out.values())}
            print(s, cfg, stats[f"{s}_{cfg}"], flush=True)
    pool, mp = G.hard_pool(a)
    ok = orig_pool(a.variant)
    sc_old = pd.concat([pd.read_csv(f) for f in sorted((ORIG / a.variant / "score").glob("chunk_[0-9][0-9][0-9].csv"))],
                       ignore_index=True).set_index("pool_id")
    new_ids = [k for k, s in enumerate(pool) if G.skey(s) not in ok]
    want = {pool[k].composition.reduced_formula for k in new_ids}
    ba, bm = G.alex_by_formula(want), G.mp20_by_formula(want)
    res = Parallel(n_jobs=a.n_jobs)(delayed(G.score_one)(pool[k], None, ba.get(f, []), bm.get(f, []))
                                    for k in new_ids for f in [pool[k].composition.reduced_formula])
    new = dict(zip(new_ids, res))
    rows = []
    for k, s in enumerate(pool):
        if k in new:
            rows.append(dict(pool_id=k, formula=s.composition.reduced_formula, **new[k]))
        else:
            x = sc_old.loc[ok[G.skey(s)]].to_dict()
            x["pool_id"] = k
            rows.append(x)
    (hd / "score").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(hd / "score" / "chunk_000.csv", index=False)
    stats["pool"] = {"structures": len(pool), "from_original": len(pool) - len(new_ids), "scored_new": len(new_ids)}
    print(stats["pool"], flush=True)
    (hd / "SEED_REPORT_prep.json").write_text(json.dumps(stats, indent=1))


def relax_stage(a):
    import torch
    assert torch.cuda.is_available(), "no GPU visible"
    hd = G.hard_dir("", a.variant)
    pool, _ = pickle.load(open(hd / "pool.pkl", "rb"))
    ok = orig_pool(a.variant)
    rl_old = {}
    for f in sorted((ORIG / a.variant / "relax").glob("chunk_[0-9][0-9][0-9][0-9][0-9].pkl")):
        d = pickle.load(open(f, "rb"))
        for k, r in enumerate(d["results"]):
            rl_old[d["start"] + k] = r
    new_ids = [k for k, s in enumerate(pool) if G.skey(s) not in ok]
    res = G.relax([pool[k] for k in new_ids], a.device)
    new = {k: (dict(energy=e0, energy_relaxed=e, natoms=len(pool[k]), relaxed=s.as_dict()) if s is not None
               else dict(error="relaxation failed", natoms=len(pool[k]))) for k, (e0, e, s) in zip(new_ids, res)}
    out = [new[k] if k in new else rl_old[ok[G.skey(s)]] for k, s in enumerate(pool)]
    (hd / "relax").mkdir(exist_ok=True)
    pickle.dump({"start": 0, "results": out}, open(hd / "relax" / "chunk_00000.pkl", "wb"))
    rep = {"structures": len(pool), "from_original": len(pool) - len(new_ids), "relaxed_new": len(new_ids),
           "failed_new": sum("error" in new[k] for k in new)}
    print(rep, flush=True)
    (hd / "SEED_REPORT_relax.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prep", "relax"])
    ap.add_argument("--variant", choices=["hard", "ss"], required=True)
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    a.tag, a.limit = "", None
    prep(a) if a.stage == "prep" else relax_stage(a)

"""P5 (COMPUTE_PLAN_20261121.md): does R(raw, relaxed) track the energy released by relaxation for
every R formulation, or only for F0?

Pairs: the 35,000 test + generated structures (data/n13_full/sets) and their MACE-MP-0b3 relaxed
versions (gen_sets/mp20/n14_relaxed_<set>.pkl, ids row<i>). Energy released per atom and energy
above hull of the raw structure from data/n13_full_relaxall.json.
Raw vectors: F0 from the n13 identity chunks, F1/F3/F9 from data/n15_formulations/.
Relaxed vectors: featurised here (stage featurize) for F0, F1, F3, F9.
Formulations scored: F0, F1, F3, F5, F6, F7, F9, F9i, F9l, F9c, F10 (b15_formulations.py).
Reported: Spearman of R(raw, relaxed) with energy released and with raw E_hull, per set and pooled.

Run (novelty_env):  python b20_relax_forms.py featurize --form F --n-jobs 32
                    python b20_relax_forms.py analyze      ->  data/n20_relax_forms.json
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import b15_formulations as b15  # noqa: E402
from ndutils.paths import DATA_DIR  # noqa: E402

OUT = DATA_DIR / "n20_relax_forms"
SETS = ["test", "gen_mattergen", "gen_diffcsp", "gen_diffcsppp", "gen_cdvae", "gen_adit", "gen_chemeleon"]
FORMS = ["F0", "F1", "F3", "F5", "F6", "F7", "F9", "F9i", "F9l", "F9c", "F10"]
BASE = {"F5": "F0", "F6": "F0", "F7": "F0", "F10": "F0", "F9i": "F9", "F9l": "F9", "F9c": "F9"}


def featurise_one_form(form, n_jobs):
    from joblib import Parallel, delayed
    from ndutils import rfeatures as rf
    if form == "F9":
        from xtaldist import structure_to_rext

        def one(s):
            try:
                v = np.asarray(structure_to_rext(s, k=40, with_metadata=False).vector(), float)
                aug = rf.build_augmented(s.cart_coords, np.zeros((len(s), 1)), 0.0)
                v[-5:] = rf.gauss_feature(s, float(rf.compute_amd(s, aug, 1, w_chem=0.0)[0]))
                return v
            except Exception:
                return None
    else:
        cfg = {"F0": dict(emb="mv832", w=0.5), **b15.FEATURISED}[form]
        emb = b15._embedding(cfg["emb"])

        def one(s):
            try:
                return rf.f_r_vector(rf.r_descriptor(s, emb, k=b15.K, w_chem=cfg["w"], scale="lc"))
            except Exception:
                return None
    for s in SETS:
        fp = OUT / form / f"relaxed_{s}.npz"
        if fp.exists():
            continue
        d = pickle.load(open(DATA_DIR / "gen_sets" / "mp20" / f"n14_relaxed_{s}.pkl", "rb"))
        t0 = time.time()
        rows = b15.safe_map(one, d["structures"], n_jobs)
        dim = next(len(r) for r in rows if r is not None)
        X = np.vstack([r if r is not None else np.full(dim, np.nan) for r in rows])
        fp.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(fp, rows=X, ok=np.isfinite(X).all(1),
                            index=np.array([int(i[3:]) for i in d["ids"]]))
        print(f"[{form}] relaxed {s}: {len(rows)} ({time.time()-t0:.0f}s)", flush=True)


def analyze():
    fp = DATA_DIR / "n20_relax_forms.json"
    if fp.exists():
        raise FileExistsError(fp)
    full = json.load(open(DATA_DIR / "n13_full_relaxall.json"))["sets"]
    out = {"forms": {}}
    for form in FORMS:
        base = BASE.get(form, form)
        Xt, _ = b15.rows_for(form, "train")
        T, norm = b15.metric_for(form, Xt)
        res, pooled_x, pooled_e = {}, [], []
        for s in SETS:
            Xr, okr = b15.rows_for(form, s)
            d = np.load(OUT / base / f"relaxed_{s}.npz")
            idx, Xa, oka = d["index"], d["rows"], d["ok"]
            m = oka & okr[idx]
            x = b15.pair_dist(T(Xr[idx[m]]), T(Xa[m]), norm)
            rel = {o["i"]: o for o in full[s]["relax"]}
            ed = np.array([rel[i].get("e_drop_per_atom", np.nan) for i in idx[m]], float)
            eh = np.asarray(full[s]["ehull"], float)[idx[m]]
            g1, g2 = np.isfinite(ed) & np.isfinite(x), np.isfinite(eh) & np.isfinite(x)
            res[s] = {"n": int(g1.sum()), "spearman_e_drop": float(spearmanr(x[g1], ed[g1])[0]),
                      "spearman_ehull_raw": float(spearmanr(x[g2], eh[g2])[0])}
            pooled_x.append(x[g1]); pooled_e.append(ed[g1])
        res["pooled_spearman_e_drop"] = float(spearmanr(np.concatenate(pooled_x), np.concatenate(pooled_e))[0])
        out["forms"][form] = res
        print(form, "pooled %.3f" % res["pooled_spearman_e_drop"],
              {s[4:] if s.startswith("gen_") else s: round(res[s]["spearman_e_drop"], 2) for s in SETS}, flush=True)
    fp.write_text(json.dumps(out, indent=1))
    print(f"wrote {fp}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="stage", required=True)
    f = sub.add_parser("featurize")
    f.add_argument("--form", required=True, choices=["F0", "F1", "F3", "F9"])
    f.add_argument("--n-jobs", type=int, default=32)
    sub.add_parser("analyze")
    args = ap.parse_args()
    if args.stage == "featurize":
        featurise_one_form(args.form, args.n_jobs)
    else:
        analyze()


if __name__ == "__main__":
    main()

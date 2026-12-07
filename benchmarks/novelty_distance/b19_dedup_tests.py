"""P2 revised (COMPUTE_PLAN_20261121.md): duplicate detection where duplicates exist.

Test 2  generator uniqueness: the raw 10k xtalmet outputs of each generator (not deduplicated).
        Ground truth: StructureMatcher (pymatgen defaults) on every same-formula pair within a set
        (groups above MAX_GROUP members: MAX_GROUP_PAIRS random pairs, seed 0).
Test 3  synthetic duplicates of the 5,000 MP-20 test structures (data/n13_full/sets/test.pkl):
          iso       random rigid isometry            super    random supercell
          permute   sites in random order            conv     conventional standard cell
          refined   symmetrised (refined) cell       strain   random symmetric strain, components N(0, 0.5 %)
          noise002  0.02 A Cartesian noise           mace     MACE-MP-0b3 relaxed (b13_energy.py)
          esen      eSEN-30M-OMAT relaxed (first 500, b13_energy.py --calc esen)
        positive pair = (structure, its variant); also checked with StructureMatcher.
        hard negatives = (test structure, MP-20 training structure of the same reduced formula),
        up to 20 per test structure, StructureMatcher says no match.
Formulations (b15_formulations.py): featurised F0, F1, F3, F9; derived from F0: F5, F6, F7, F10.

Stages
  build                          variant sets -> data/n19_dedup/sets/*.pkl
  featurize --form F --sets ...  -> data/n19_dedup/<F>/<set>.npz
  labels --part gen|syn          StructureMatcher ground truth -> data/n19_dedup/labels_<part>.pkl
  analyze                        -> data/n19_dedup_tests.json
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import b15_formulations as b15  # noqa: E402
from ndutils.paths import DATA_DIR  # noqa: E402

OUT = DATA_DIR / "n19_dedup"
N13 = DATA_DIR / "n13_full"
GENS = ["mattergen", "diffcsp", "diffcsppp", "cdvae", "adit", "chemeleon"]
VARIANTS = ["iso", "super", "permute", "conv", "refined", "strain", "noise002", "mace", "esen"]
FEATURISED = ["F0", "F1", "F3", "F9"]
DERIVED = {"F5": "F0", "F6": "F0", "F7": "F0", "F10": "F0", "F9i": "F9", "F9l": "F9", "F9c": "F9"}
MAX_GROUP, MAX_GROUP_PAIRS = 300, 20000
T_FRAC = [0.90, 0.95, 0.99]  # recall levels on synthetic relaxation duplicates used to calibrate t


def set_names():
    return [f"gen10k_{g}" for g in GENS] + ["syn_base"] + [f"syn_{v}" for v in VARIANTS]


def load(name):
    if name == "train":
        from ndutils.structures import load_mp20
        return load_mp20("train", seed=0)[0]
    return pickle.load(open(OUT / "sets" / f"{name}.pkl", "rb"))


# ------------------------------------------------------------------------------------------ build
def build():
    from pymatgen.core import Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    from ndutils.corruptions import isometry, make_supercell
    from ndutils.structures import load_xtalmet
    from b13_pilot import cart_noise
    (OUT / "sets").mkdir(parents=True, exist_ok=True)

    def save(name, S, idx):
        fp = OUT / "sets" / f"{name}.pkl"
        if not fp.exists():
            pickle.dump({"structures": S, "base_index": list(idx)}, open(fp, "wb"))
            print(f"{name}: {len(S)}", flush=True)
    for g in GENS:
        S = load_xtalmet(g)
        save(f"gen10k_{g}", S, range(len(S)))
    base = pickle.load(open(N13 / "sets" / "test.pkl", "rb"))["structures"]
    save("syn_base", base, range(len(base)))
    rng = np.random.default_rng(0)

    def safe(fn):
        out, idx = [], []
        for i, s in enumerate(base):
            try:
                t = fn(s)
                if t is not None:
                    out.append(t); idx.append(i)
            except Exception:
                pass
        return out, idx

    def permute(s):
        order = rng.permutation(len(s))
        return Structure(s.lattice, [s[i].species for i in order], [s[i].frac_coords for i in order])

    def strain(s):
        e = rng.normal(0.0, 0.005, (3, 3))
        t = s.copy(); t.apply_strain(0.5 * (e + e.T)); return t
    builders = {
        "iso": lambda s: isometry(s, rng), "super": lambda s: make_supercell(s, rng), "permute": permute,
        "conv": lambda s: SpacegroupAnalyzer(s, symprec=0.01).get_conventional_standard_structure(),
        "refined": lambda s: SpacegroupAnalyzer(s, symprec=0.01).get_refined_structure(),
        "strain": strain, "noise002": lambda s: cart_noise(s, 0.02, rng)}
    for v, fn in builders.items():
        if not (OUT / "sets" / f"syn_{v}.pkl").exists():
            save(f"syn_{v}", *safe(fn))
    for v, sub in (("mace", "C"), ("esen", "C_esen")):
        rel = {}
        for f in sorted((N13 / sub).glob("test_relax_[0-9][0-9][0-9][0-9][0-9].pkl")):
            c = pickle.load(open(f, "rb"))
            for k, r in enumerate(c["results"]):
                if "relaxed" in r:
                    rel[c["start"] + k] = r["relaxed"]
        idx = sorted(rel)
        save(f"syn_{v}", [Structure.from_dict(rel[i]) for i in idx], idx)


# -------------------------------------------------------------------------------------- featurize
def featurize(form, names, n_jobs):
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
    for name in names:
        fp = OUT / form / f"{name}.npz"
        if fp.exists():
            continue
        S = load(name)["structures"]
        t0 = time.time()
        rows = b15.safe_map(one, S, n_jobs)
        dim = next(len(r) for r in rows if r is not None)
        X = np.vstack([r if r is not None else np.full(dim, np.nan) for r in rows])
        fp.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(fp, rows=X, ok=np.isfinite(X).all(1))
        print(f"[{form}] {name}: {len(S)} ({time.time()-t0:.0f}s)", flush=True)


# ----------------------------------------------------------------------------------------- labels
def sm_fit(a, b):
    from pymatgen.analysis.structure_matcher import StructureMatcher
    try:
        return bool(StructureMatcher().fit(a, b))
    except Exception:
        return False


def labels(part, n_jobs):
    from joblib import Parallel, delayed
    fp = OUT / f"labels_{part}.pkl"
    if fp.exists():
        raise FileExistsError(fp)
    rng = np.random.default_rng(0)
    out = {}
    if part == "gen":
        for g in GENS:
            S = load(f"gen10k_{g}")["structures"]
            groups = {}
            for i, s in enumerate(S):
                groups.setdefault(s.composition.reduced_formula, []).append(i)
            pairs = []
            for idx in groups.values():
                if len(idx) < 2:
                    continue
                allp = [(a, b) for k, a in enumerate(idx) for b in idx[k + 1:]]
                if len(idx) > MAX_GROUP:
                    allp = [allp[k] for k in rng.choice(len(allp), MAX_GROUP_PAIRS, replace=False)]
                pairs += allp
            t0 = time.time()
            y = Parallel(n_jobs=n_jobs, batch_size=128)(delayed(sm_fit)(S[a], S[b]) for a, b in pairs)
            out[g] = {"pairs": np.asarray(pairs, int), "label": np.asarray(y, bool),
                      "n_groups_multi": sum(len(v) > 1 for v in groups.values()),
                      "max_group": max(len(v) for v in groups.values())}
            print(f"[labels gen] {g}: {len(pairs)} same-formula pairs, {int(np.sum(y))} duplicates "
                  f"({time.time()-t0:.0f}s)", flush=True)
    else:
        base = load("syn_base")["structures"]
        for v in VARIANTS:
            d = load(f"syn_{v}")
            y = Parallel(n_jobs=n_jobs, batch_size=64)(
                delayed(sm_fit)(base[i], s) for i, s in zip(d["base_index"], d["structures"]))
            out[v] = {"base_index": np.asarray(d["base_index"]), "label": np.asarray(y, bool)}
            print(f"[labels syn] {v}: {len(y)} pairs, StructureMatcher match {np.mean(y):.3f}", flush=True)
        train = load("train")
        tf = {}
        for j, s in enumerate(train):
            tf.setdefault(s.composition.reduced_formula, []).append(j)
        neg = []
        for i, s in enumerate(base):
            c = tf.get(s.composition.reduced_formula, [])
            if len(c) > 20:
                c = list(rng.choice(c, 20, replace=False))
            neg += [(i, j) for j in c]
        y = Parallel(n_jobs=n_jobs, batch_size=128)(delayed(sm_fit)(base[i], train[j]) for i, j in neg)
        out["negatives"] = {"pairs": np.asarray(neg, int), "label": np.asarray(y, bool)}
        print(f"[labels syn] test-train same formula: {len(neg)} pairs, {int(np.sum(y))} duplicates", flush=True)
    pickle.dump(out, open(fp, "wb"))


# ---------------------------------------------------------------------------------------- analyze
def rows(form, name):
    base = DERIVED.get(form, form)
    if name == "train":
        if base == "F0":
            X = np.load(b15.F_TRAIN_F0)
            return X, np.isfinite(X).all(1)
        d = np.load(b15.OUT / base / "train.npz")
        return d["rows"], d["ok"]
    d = np.load(OUT / base / f"{name}.npz")
    return d["rows"], d["ok"]


def analyze():
    from sklearn.metrics import roc_auc_score
    fp = DATA_DIR / "n19_dedup_tests.json"
    if fp.exists():
        raise FileExistsError(fp)
    Lg = pickle.load(open(OUT / "labels_gen.pkl", "rb"))
    Ls = pickle.load(open(OUT / "labels_syn.pkl", "rb"))
    out = {"forms": {}}
    for form in FEATURISED + list(DERIVED):
        Xt, okt = rows(form, "train")
        T, norm = b15.metric_for(form, Xt)
        Rt = T(np.where(okt[:, None], Xt, 0.0))
        Xb, okb = rows(form, "syn_base")
        B = T(np.where(okb[:, None], Xb, 0.0))
        res = {"synthetic": {}, "generators": {}}
        # synthetic positives per variant (constructed and confirmed by StructureMatcher)
        pos_rel = []
        for v in VARIANTS:
            Xv, okv = rows(form, f"syn_{v}")
            V = T(np.where(okv[:, None], Xv, 0.0))
            bi = Ls[v]["base_index"]
            m = okv & okb[bi]
            d = b15.pair_dist(V[m], B[bi[m]], norm)
            lab = Ls[v]["label"][m]
            res["synthetic"][v] = {"n": int(m.sum()), "sm_confirmed": float(lab.mean()),
                                   "median_d_confirmed": float(np.median(d[lab])) if lab.any() else None,
                                   "d_confirmed": d[lab]}
            if v in ("mace", "esen", "strain", "noise002", "refined", "conv"):
                pos_rel.append(d[lab])
        npair = Ls["negatives"]["pairs"]
        ok_n = okb[npair[:, 0]] & okt[npair[:, 1]]
        dn = b15.pair_dist(B[npair[ok_n, 0]], Rt[npair[ok_n, 1]], norm)
        ln = Ls["negatives"]["label"][ok_n]
        neg = dn[~ln]
        for v in VARIANTS:
            dv = res["synthetic"][v].pop("d_confirmed")
            res["synthetic"][v]["auc_vs_hard_negatives"] = float(roc_auc_score(
                np.r_[np.ones(len(dv)), np.zeros(len(neg))], -np.r_[dv, neg])) if len(dv) else None
        pos = np.concatenate(pos_rel)
        thr = {str(f): float(np.quantile(pos, f)) for f in T_FRAC}
        res["calibrated_t"] = thr
        res["hard_negatives_below_t"] = {k: float((neg < t).mean()) for k, t in thr.items()}
        # generators
        for g in GENS:
            Xg, okg = rows(form, f"gen10k_{g}")
            G = T(np.where(okg[:, None], Xg, 0.0))
            P, y = Lg[g]["pairs"], Lg[g]["label"]
            m = okg[P[:, 0]] & okg[P[:, 1]]
            d = b15.pair_dist(G[P[m, 0]], G[P[m, 1]], norm)
            yy = y[m]
            r = {"n_pairs": int(m.sum()), "n_duplicates": int(yy.sum()),
                 "auc": float(roc_auc_score(yy, -d)) if 0 < yy.sum() < len(yy) else None}
            for k, t in thr.items():
                flag = d < t
                r[f"t{k}"] = {"recall": float(flag[yy].mean()) if yy.any() else None,
                              "precision": float(yy[flag].mean()) if flag.any() else None}
            res["generators"][g] = r
        out["forms"][form] = res
        print(form, "syn AUC", {v: round(res["synthetic"][v]["auc_vs_hard_negatives"] or 0, 3) for v in VARIANTS},
              "| gen AUC", {g: round(res["generators"][g]["auc"] or 0, 3) for g in GENS}, flush=True)
    fp.write_text(json.dumps(out, indent=1))
    print(f"wrote {fp}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="stage", required=True)
    sub.add_parser("build")
    f = sub.add_parser("featurize")
    f.add_argument("--form", required=True, choices=FEATURISED)
    f.add_argument("--sets", nargs="+", default=None)
    f.add_argument("--n-jobs", type=int, default=32)
    lb = sub.add_parser("labels")
    lb.add_argument("--part", required=True, choices=["gen", "syn"])
    lb.add_argument("--n-jobs", type=int, default=32)
    sub.add_parser("analyze")
    args = ap.parse_args()
    if args.stage == "build":
        build()
    elif args.stage == "featurize":
        featurize(args.form, args.sets or set_names(), args.n_jobs)
    elif args.stage == "labels":
        labels(args.part, args.n_jobs)
    else:
        analyze()


if __name__ == "__main__":
    main()

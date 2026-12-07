"""N15 (COMPUTE_PLAN_20261121.md P1): chemistry sensitivity and copy detection across R formulations.

Formulations (COMPUTE_PLAN §1):
  F0  R: k=50, lambda=0.5, early fusion, MatterVial-832, lc, Gaussian, L-inf        (stored, b13)
  F1  F0 with MatterVial PCA-15 embedding                                            (featurised)
  F2  F0 with Pettifor 1-D embedding                                                 (featurised)
  F3  F0 at lambda=0.75                                                              (featurised)
  F4  F0 at lambda=1.0                                                               (featurised)
  F5  R_eucl: F0 vector, graded dims z-scored on train, Gaussian raw, Euclidean      (derived)
  F6  R_stab: F0 vector, weights [1, j^(-1/3), 0.01, 0.01, 1], L-inf                 (derived)
  F7  R_w: F0 vector, weights [1, 0.25, 0.02, 0.01, 1], L-inf                        (derived)
  F9  R_ext: structure_to_rext (k=40, PCA-15 AMD_chem, NMF-30 composition) with the
      a0-scaled Gaussian block, dims 0:152 z-scored, Gaussian raw, Euclidean          (featurised)
  F10 R_crys: F0 crystal blocks only (log s, crystal shape), L-inf                   (derived)
  R_ext variants (derived from F9 rows; layout k=40: [lc_geo | geo shape 40 | chem 40 | lc_lat |
  lat shape 40 | composition 30 | Gaussian 5], graded dims z-scored on train as in F9):
  F9i R_ext with L-inf instead of Euclidean
  F9l R_ext with lattice blocks (lc_lat, lat shape) weighted 0.1 (R_stab analogue), Euclidean
  F9c R_ext without the composition block, Euclidean

Sets: MP-20 train (reference, 27,136), the N13 query sets (data/n13_full/sets), and a
relabelling set: 1,000 MP-20 test structures (n13 test set, >= 2 elements) with every element
replaced by a random other element at fixed geometry (seed 0).

Stage "featurize --form F --set S": writes data/n15_formulations/<F>/<S>.npz (rows, ok).
Stage "analyze": for each formulation
  relabel   distance between each test structure and its relabelled copy, against the
            distance of the 0.03 A noise control to its source (AUC: chemistry change vs small
            geometric noise)
  copies    ROC AUC against the union StructureMatcher labels (n14_copy_fair_v2.json) for
            nearest-neighbour distance without formula condition, and nearest same-formula
            distance over all training structures of that formula
  formula   fraction of the 5 % closest test+generated pairs whose nearest neighbour has a
            different reduced formula
  -> data/n15_formulations.json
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

from ndutils import rfeatures as rf  # noqa: E402
from ndutils.paths import DATA_DIR, MP20_DIR  # noqa: E402

OUT = DATA_DIR / "n15_formulations"
N13 = DATA_DIR / "n13_full"
F_TRAIN_F0 = DATA_DIR / "n13_pilot_cache" / "main" / "f_train.npy"
K = 50
QUERY = ["test", "gen_mattergen", "gen_diffcsp", "gen_diffcsppp", "gen_cdvae", "gen_adit",
         "gen_chemeleon"]
FEATURISED = {"F1": dict(emb="pca15", w=0.5), "F2": dict(emb="pettifor", w=0.5),
              "F3": dict(emb="mv832", w=0.75), "F4": dict(emb="mv832", w=1.0), "F9": dict()}
W_STAB = np.concatenate([[1.0], np.arange(1, K + 1, dtype=float) ** (-1 / 3), [0.01],
                         np.full(K, 0.01), np.ones(5)])
W_W = np.concatenate([[1.0], np.full(K, 0.25), [0.02], np.full(K, 0.01), np.ones(5)])
W_CRYS = np.concatenate([np.ones(K + 1), np.zeros(K + 1 + 5)])


# ---------------------------------------------------------------------------------------- sets
def load_set(name):
    if name == "train":
        from ndutils.structures import load_mp20
        return load_mp20("train", seed=0)[0]
    if name == "relabel":
        return pickle.load(open(OUT / "relabel.pkl", "rb"))["structures"]
    return pickle.load(open(N13 / "sets" / f"{name}.pkl", "rb"))["structures"]


def build_relabel(n=1000):
    fp = OUT / "relabel.pkl"
    if fp.exists():
        return
    from ndutils.rfeatures import load_static_embeddings
    els = sorted(e for e in load_static_embeddings() if e not in ("H", "He", "Ne", "Ar", "Kr", "Xe"))
    test = load_set("test")
    rng = np.random.default_rng(0)
    out, src = [], []
    for i, s in enumerate(test):
        old = [str(e) for e in s.composition.elements]
        if len(old) < 2:
            continue
        new = list(rng.choice([e for e in els if e not in old], size=len(old), replace=False))
        t = s.copy()
        t.replace_species(dict(zip(old, new)))
        t.scale_lattice(s.volume)
        out.append(t)
        src.append(i)
        if len(out) == n:
            break
    OUT.mkdir(parents=True, exist_ok=True)
    pickle.dump({"structures": out, "test_index": src}, open(fp, "wb"))


# ------------------------------------------------------------------------------------ featurize
def _embedding(name):
    from xtaldist.embeddings import Embedding, load_embeddings
    if name == "mv832":
        return rf.load_static_embeddings()
    if name == "pca15":
        return load_embeddings(Embedding.MATTERVIAL_PCA, pca_dim=15)
    if name == "pettifor":
        return load_embeddings(Embedding.PETTIFOR)
    raise ValueError(name)


def featurize(form, set_name, n_jobs, limit=None):
    from joblib import Parallel, delayed
    fp = OUT / form / f"{set_name}{'_lim' if limit else ''}.npz"
    if fp.exists():
        print(f"exists {fp}")
        return
    S = load_set(set_name)[:limit]
    cfg = FEATURISED[form]
    if form == "F9":
        from xtaldist import structure_to_rext

        def one(s):
            try:
                v = np.asarray(structure_to_rext(s, k=40, with_metadata=False).vector(), float)
                aug = rf.build_augmented(s.cart_coords, np.zeros((len(s), 1)), 0.0)
                a0 = float(rf.compute_amd(s, aug, 1, w_chem=0.0)[0])
                v[-5:] = rf.gauss_feature(s, a0)
                return v
            except Exception:
                return None
    else:
        emb = _embedding(cfg["emb"])

        def one(s):
            try:
                return rf.f_r_vector(rf.r_descriptor(s, emb, k=K, w_chem=cfg["w"], scale="lc"))
            except Exception:
                return None
    t0 = time.time()
    rows = Parallel(n_jobs=n_jobs, batch_size=16)(delayed(one)(s) for s in S)
    dim = next(len(r) for r in rows if r is not None)
    X = np.full((len(rows), dim), np.nan)
    for i, r in enumerate(rows):
        if r is not None:
            X[i] = r
    ok = np.isfinite(X).all(1)
    fp.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(fp, rows=X, ok=ok)
    print(f"[{form}] {set_name}: {len(S)} structures, {ok.sum()} ok, dim {dim}, "
          f"{time.time()-t0:.0f}s", flush=True)


def safe_map(fn, items, n_jobs, chunk=512):
    """joblib map that survives worker crashes (segfaults in compiled code). A chunk whose worker
    dies is bisected and both halves are retried in parallel until the crashing items are isolated;
    those return None."""
    from joblib import Parallel, delayed
    from joblib.externals.loky.process_executor import TerminatedWorkerError
    crashed = []

    def run(part):
        try:
            # n_jobs >= 2 keeps every item in a worker process (n_jobs=1 runs in the main process)
            return Parallel(n_jobs=max(2, min(n_jobs, len(part))), batch_size=8)(delayed(fn)(x) for x in part)
        except TerminatedWorkerError:
            if len(part) == 1:
                crashed.append(1)
                return [None]
            h = len(part) // 2
            return run(part[:h]) + run(part[h:])
    out = []
    for a in range(0, len(items), chunk):
        out += run(items[a:a + chunk])
    if crashed:
        print(f"[safe_map] {len(crashed)} items crashed the worker and were set to NaN", flush=True)
    return out


# ------------------------------------------------------------------------------------- analyze
def f0_rows(set_name):
    if set_name == "train":
        X = np.load(F_TRAIN_F0)
        return X, np.isfinite(X).all(1)
    if set_name == "relabel":
        d = np.load(OUT / "F0" / "relabel.npz")
        return d["rows"], d["ok"]
    rows = []
    for f in sorted((N13 / "A").glob(f"{set_name}_[0-9][0-9][0-9][0-9][0-9].json")):
        rows += json.loads(f.read_text())["f_r"]
    X = np.asarray(rows, float)
    return X, np.isfinite(X).all(1)


REXT_LAT = np.r_[81:122]
REXT_COMP = np.r_[122:152]


def rows_for(form, set_name):
    base = "F0" if form in ("F0", "F5", "F6", "F7", "F10") else ("F9" if form.startswith("F9") else form)
    if base == "F0":
        return f0_rows(set_name)
    d = np.load(OUT / base / f"{set_name}.npz")
    return d["rows"], d["ok"]


def metric_for(form, X_train):
    """Return transform(X) and norm ('inf' or 'l2') so distance = norm(T(a) - T(b))."""
    if form in ("F0", "F1", "F2", "F3", "F4"):
        return (lambda X: X), "inf"
    if form == "F6":
        return (lambda X: X * W_STAB), "inf"
    if form == "F7":
        return (lambda X: X * W_W), "inf"
    if form == "F10":
        return (lambda X: X * W_CRYS), "inf"
    ok = np.isfinite(X_train).all(1)
    g = X_train.shape[1] - 5
    mu, sd = X_train[ok, :g].mean(0), X_train[ok, :g].std(0) + 1e-12
    z = lambda X: np.hstack([(X[:, :g] - mu) / sd, X[:, g:]])
    if form == "F9i":
        return z, "inf"
    if form == "F9l":
        w = np.ones(X_train.shape[1]); w[REXT_LAT] = 0.1
        return (lambda X: z(X) * w), "l2"
    if form == "F9c":
        keep = np.setdiff1d(np.arange(X_train.shape[1]), REXT_COMP)
        return (lambda X: z(X)[:, keep]), "l2"
    return z, "l2"


def pair_dist(A, B, norm):
    d = A - B
    return np.abs(d).max(1) if norm == "inf" else np.linalg.norm(d, axis=1)


def nn_dist(Q, R, norm, chunk=256):
    out = np.full(len(Q), np.nan)
    idx = np.full(len(Q), -1)
    for a in range(0, len(Q), chunk):
        q = Q[a:a + chunk]
        if norm == "inf":
            d = np.full((len(q), len(R)), np.inf)
            for c in range(0, len(R), 4096):
                d[:, c:c + 4096] = np.abs(q[:, None, :] - R[None, c:c + 4096]).max(-1)
        else:
            d = np.sqrt(np.maximum((q ** 2).sum(1)[:, None] + (R ** 2).sum(1)[None]
                                   - 2 * q @ R.T, 0.0))
        idx[a:a + chunk] = d.argmin(1)
        out[a:a + chunk] = d.min(1)
    return out, idx


def analyze(forms, fp=None, labels_n21=False):
    from pymatgen.core import Composition
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    df = pd.read_csv(MP20_DIR / "train.csv", index_col=0)
    tf = np.array([Composition(f).reduced_formula for f in df["pretty_formula"]])
    labels = json.load(open(DATA_DIR / "n14_copy_fair_v2.json"))
    fair = pickle.load(open(DATA_DIR / "n14_copy_fair_v2_labels.pkl", "rb"))  # b14_copy_fair --labels-out
    rel = pickle.load(open(OUT / "relabel.pkl", "rb"))
    noise_src = pickle.load(open(N13 / "sets" / "train_noise_0.03.pkl", "rb"))["source_train_index"]
    out = {"labels": "n14_copy_fair_v2", "n_copies": labels["n_copies_union"], "forms": {}}
    if labels_n21:  # exhaustive same-formula StructureMatcher labels (b21_copy_exhaustive.py)
        n21 = pickle.load(open(DATA_DIR / "n21" / "labels.pkl", "rb"))
        for s_ in fair:
            fair[s_] = dict(fair[s_], copy=[bool(n21[(s_, int(i))]["match"]) for i in fair[s_]["index"]])
        out.update(labels="n21 exhaustive", n_copies=int(sum(bool(v["match"]) for v in n21.values())))
    for form in forms:
        t0 = time.time()
        Xt, okt = rows_for(form, "train")
        T, norm = metric_for(form, Xt)
        Rt = T(np.where(okt[:, None], Xt, 0.0))
        res = {"norm": norm}
        # relabel vs small geometric noise
        Xte, okte = rows_for(form, "test")
        Xr, okr = rows_for(form, "relabel")
        ti = np.asarray(rel["test_index"])
        m = okr & okte[ti]
        d_rel = pair_dist(T(Xr[m]), T(Xte[ti][m]), norm)
        Xn, okn = rows_for(form, "train_noise_0.03")
        src = np.asarray(noise_src)
        mn = okn & okt[src]
        d_noise = pair_dist(T(Xn[mn]), Rt[src[mn]], norm)
        res["relabel"] = {"n": int(m.sum()), "median": float(np.median(d_rel)),
                          "noise003_median": float(np.median(d_noise)),
                          "auc_relabel_vs_noise003": float(roc_auc_score(
                              np.r_[np.ones(len(d_rel)), np.zeros(len(d_noise))],
                              np.r_[d_rel, d_noise]))}
        # copy detection on test + generated
        y_all, d_any, d_form, diff_formula = [], [], [], []
        by_formula = {}
        for j, f in enumerate(tf):
            if okt[j]:
                by_formula.setdefault(f, []).append(j)
        for s in QUERY:
            Xq, okq = rows_for(form, s)
            Q = T(np.where(okq[:, None], Xq, 0.0))
            d, i = nn_dist(Q, Rt[okt], norm)
            i = np.flatnonzero(okt)[i]
            lab = fair[s]
            qf_map = dict(zip(lab["index"], lab["formula"]))
            y_map = dict(zip(lab["index"], lab["copy"]))
            for r in lab["index"]:
                qf = {r: qf_map[r]}
                y = {r: y_map[r]}
                cand = by_formula.get(qf[r], [])
                if okq[r] and cand:
                    dc = pair_dist(np.repeat(Q[r:r + 1], len(cand), 0), Rt[cand], norm).min()
                else:
                    dc = np.inf
                y_all.append(y[r]); d_any.append(d[r] if okq[r] else np.inf); d_form.append(dc)
                diff_formula.append(tf[i[r]] != qf[r])
        y = np.asarray(y_all); da = np.asarray(d_any); dfm = np.asarray(d_form)
        dfo = np.asarray(diff_formula)
        big = np.nanmax(da[np.isfinite(da)]) * 10
        res["copy_auc_nn_any"] = float(roc_auc_score(y, -np.minimum(da, big)))
        res["copy_auc_same_formula"] = float(roc_auc_score(y, -np.minimum(dfm, big)))
        hf = np.isfinite(dfm)
        res["copy_auc_same_formula_filtered"] = float(roc_auc_score(y[hf], -dfm[hf]))
        q5 = np.quantile(da[np.isfinite(da)], 0.05)
        close = da <= q5
        res["closest5pct"] = {"threshold": float(q5),
                              "frac_different_formula": float(dfo[close].mean()),
                              "frac_copies": float(y[close].mean())}
        out["forms"][form] = res
        print(f"[{form}] relabel median {res['relabel']['median']:.4f} vs noise0.03 "
              f"{res['relabel']['noise003_median']:.4f} (AUC {res['relabel']['auc_relabel_vs_noise003']:.3f}); "
              f"copy AUC any {res['copy_auc_nn_any']:.3f} same-formula {res['copy_auc_same_formula']:.3f}; "
              f"closest 5% diff-formula {res['closest5pct']['frac_different_formula']:.3f} "
              f"({time.time()-t0:.0f}s)", flush=True)
    fp = fp or DATA_DIR / "n15_formulations.json"
    if fp.exists():
        raise FileExistsError(fp)
    fp.write_text(json.dumps(out, indent=1))
    print(f"wrote {fp}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="stage", required=True)
    f = sub.add_parser("featurize")
    f.add_argument("--form", required=True, choices=list(FEATURISED) + ["F0"])
    f.add_argument("--sets", nargs="+", required=True)
    f.add_argument("--n-jobs", type=int, default=32)
    f.add_argument("--limit", type=int, default=None)
    sub.add_parser("relabel")
    a = sub.add_parser("analyze")
    a.add_argument("--forms", nargs="+", default=["F0", "F1", "F2", "F3", "F4", "F5", "F6",
                                                  "F7", "F9", "F10"])
    a.add_argument("--out", type=Path, default=None)
    a.add_argument("--labels-n21", action="store_true")
    args = ap.parse_args()
    if args.stage == "relabel":
        build_relabel()
    elif args.stage == "featurize":
        if args.form == "F0":  # only the relabel set is missing for F0
            FEATURISED["F0"] = dict(emb="mv832", w=0.5)
        for s in args.sets:
            featurize(args.form, s, args.n_jobs, args.limit)
    else:
        analyze(args.forms, args.out, args.labels_n21)


if __name__ == "__main__":
    main()

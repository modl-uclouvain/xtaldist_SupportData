"""b15g (DESIGN_element_spaces.md, T2-T4): learned element spaces in the b15 formulation benchmark.

Forms (k = 50, lambda = 0.5, lc scale, Pettifor Gaussian block a0-scaled, L-inf, as F0-F2 of b15)
  G4 G8 G12      GM structural_network U (N = 10^5), as delivered
  G4c G8c G12c   the same, centred on the 84 well-determined elements
  C4 C8 C12      GM composition-route vectors Z, as delivered
  P4 P8 P12      MatterVial PCA at equal dimension
  S4 S8 S12      ICSD substitution PCA at equal dimension
Late fusion (k = 40, geo multiplicity averaging, Pettifor Gaussian replaced by the a0-scaled block as
F9; graded dims z-scored on train, Euclidean, as F9)
  RX4 RX8 RX12   AMD_chem from G4/G8/G12, composition MatterVial NMF-30 (F9 layout)
  RX8c           AMD_chem from G8, composition block counts @ G8 (8 values instead of 30)
  RXP4 RXP8      AMD_chem from MatterVial PCA-4/8, composition NMF-30 (equal-dimension controls of RX4/RX8,
  RXS4 RXS8      ICSD substitution PCA-4/8; added 2026-12-03, author request)
Baselines read from the stored b15 rows: F0 F1 F2 F9. The late-fusion names never start with "F9",
because b15.rows_for maps every such name to the stored F9 rows. b15.metric_for is not used, because
it would send G/C/P/S to the z-scored Euclidean branch; METRIC below is the mapping.

Stages
  featurize --form X --sets ... [--limit N]   -> <feat-dir>/<X>/<set>.npz (or <set>_lim<N>.npz);
                                                 existing files are skipped (set-level resume)
  analyze [--forms ...] [--lim N]             -> one part per (form, mask) under <parts-dir>, skipped
                                                 when present, then the merged JSON with paired
                                                 bootstrap intervals (refuses to overwrite)
  hierarchy [--forms ...]                     -> the 872 b15b triplets (MatterVial near/far), one
                                                 feature cache per form, pass rates with paired
                                                 family-bootstrap intervals (refuses to overwrite)

Masks. "primary": rows valid under every requested form (He, Ne, Ar have no GM vector and give NaN
rows). "no_kr_xe": additionally drops every train, query, noise and relabel row whose structure
contains Kr or Xe (not well determined in the GM spaces). Baselines are recomputed on each mask.

Run with novelty_env and PYTHONPATH=xtaldist-dev/src (as the registered b15 runs).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "novelty_distance"))
sys.path.insert(0, str(_HERE.parent / "metric_properties"))

import b15_formulations as b15  # noqa: E402
from ndutils import rfeatures as rf  # noqa: E402
from ndutils.paths import DATA_DIR, MP20_DIR  # noqa: E402

FEAT_DIR = b15.OUT
SETS = ["train", "test", *b15.QUERY[1:], "train_noise_0.03", "relabel"]
DIMS = (4, 8, 12)
BASELINES = ("F0", "F1", "F2", "F9")
UNDETERMINED = ("Kr", "Xe")
NO_VECTOR = ("He", "Ne", "Ar")
CHECK_ELEMENTS = NO_VECTOR + UNDETERMINED
N_BOOT = 2000

EARLY: dict[str, tuple[str, dict]] = {}
for _fam in ("G", "Gc", "C", "P", "S"):
    for _d in DIMS:
        name = f"{_fam[0]}{_d}{_fam[1:]}"
        EARLY[name] = {"G": ("gm_element_space", dict(route="net", dim=_d, centre=False)),
                       "Gc": ("gm_element_space", dict(route="net", dim=_d, centre=True)),
                       "C": ("gm_element_space", dict(route="comp", dim=_d, centre=False)),
                       "P": ("mattervial_pca", dict(pca_dim=_d)),
                       "S": ("substitution_pca", dict(pca_dim=_d))}[_fam]
LATE = {"RX4": (4, "nmf30"), "RX8": (8, "nmf30"), "RX12": (12, "nmf30"), "RX8c": (8, "gm"),
        "RXP4": (4, "nmf30"), "RXP8": (8, "nmf30"), "RXS4": (4, "nmf30"), "RXS8": (8, "nmf30")}


def late_chem(form):
    """(embedding name, kwargs) of the AMD_chem block of a late-fusion form."""
    dim = LATE[form][0]
    if form.startswith("RXP"):
        return "mattervial_pca", {"pca_dim": dim}
    if form.startswith("RXS"):
        return "substitution_pca", {"pca_dim": dim}
    return "gm_element_space", {"route": "net", "dim": dim, "centre": False}
NEW_FORMS = list(EARLY) + list(LATE)
ALL_FORMS = list(BASELINES) + NEW_FORMS


def is_late(form):
    return form == "F9" or form in LATE


def d_dependent_length(form):
    """Number of values in the vector whose count depends on the element dimension d."""
    return LATE[form][0] if form in LATE and LATE[form][1] == "gm" else 0


# ------------------------------------------------------------------------------------ featurise
def form_embedding(form):
    from xtaldist.embeddings import Embedding, load_embeddings
    kind, kw = EARLY[form]
    return load_embeddings(Embedding(kind), **kw)


def late_vector(s, chem, chem_kw, comp, comp_kw, k=40):
    """Late-fusion vector with the a0-scaled Gaussian block written over the last five values,
    exactly as b15_formulations.featurize does for F9."""
    from xtaldist.embeddings import Embedding
    from xtaldist.representation import structure_to_rep_late_fusion
    v = np.asarray(structure_to_rep_late_fusion(
        s, k=k, embedding=chem, embedding_composition=comp,
        embedding_composition_kwargs=comp_kw, gaussian_embedding=Embedding.PETTIFOR,
        chem_sort_mode="off", geo_multiplicity_average=True, sigmas=None,
        with_metadata=False, tol=1e-4, **chem_kw).vector(), float)
    aug = rf.build_augmented(s.cart_coords, np.zeros((len(s), 1)), 0.0)
    v[-5:] = rf.gauss_feature(s, float(rf.compute_amd(s, aug, 1, w_chem=0.0)[0]))
    return v


def row_fn(form):
    """Callable structure -> feature row (None on failure, e.g. an element without a vector)."""
    from xtaldist.embeddings import Embedding
    if form in LATE:
        dim, comp = LATE[form]
        gm = {"route": "net", "dim": dim, "centre": False}
        if comp == "nmf30":
            ce, ckw = Embedding.MATTERVIAL_NMF, {"nmf_dim": 30, "descriptor": "global_mean"}
        else:
            ce, ckw = Embedding.GM_ELEMENT_SPACE, dict(gm)

        chem, chem_kw = late_chem(form)

        def one(s):
            try:
                return late_vector(s, Embedding(chem), chem_kw, ce, ckw)
            except Exception:
                return None
        return one
    emb = form_embedding(form)

    def one(s):
        try:
            return rf.f_r_vector(rf.r_descriptor(s, emb, k=b15.K, w_chem=0.5, scale="lc"))
        except Exception:
            return None
    return one


def featurise_list(form, structs, n_jobs):
    from joblib import Parallel, delayed
    fn = row_fn(form)
    rows = Parallel(n_jobs=n_jobs, batch_size=16)(delayed(fn)(s) for s in structs)
    dim = next(len(r) for r in rows if r is not None)
    X = np.full((len(rows), dim), np.nan)
    for i, r in enumerate(rows):
        if r is not None:
            X[i] = r
    return X


def featurize(form, set_name, n_jobs, limit=None, feat_dir=FEAT_DIR):
    fp = Path(feat_dir) / form / f"{set_name}{f'_lim{limit}' if limit else ''}.npz"
    if fp.exists():
        print(f"exists {fp}", flush=True)
        return
    t0 = time.time()
    S = b15.load_set(set_name)[:limit]
    X = featurise_list(form, S, n_jobs)
    ok = np.isfinite(X).all(1)
    fp.parent.mkdir(parents=True, exist_ok=True)
    tmp = fp.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, rows=X, ok=ok)
    tmp.rename(fp)
    print(f"[{form}] {set_name}: {len(S)} structures, {ok.sum()} ok, dim {X.shape[1]}, "
          f"{time.time()-t0:.0f}s -> {fp}", flush=True)


# ----------------------------------------------------------------------------------- row access
_NFULL: dict[str, int] = {}


def n_full(set_name):
    if set_name not in _NFULL:
        _NFULL[set_name] = len(b15.rows_for("F1", set_name)[1])
    return _NFULL[set_name]


def rows(form, set_name, feat_dir=FEAT_DIR, lim=None):
    """(rows, ok) over the full set. With lim, a missing full file is replaced by the
    <set>_lim<lim>.npz file padded with invalid rows to the full length."""
    if form in BASELINES:
        X, ok = b15.rows_for(form, set_name)
        return np.asarray(X, float), np.asarray(ok, bool)
    full = Path(feat_dir) / form / f"{set_name}.npz"
    if full.exists():
        d = np.load(full)
        return d["rows"], d["ok"]
    if not lim:
        raise FileNotFoundError(full)
    d = np.load(Path(feat_dir) / form / f"{set_name}_lim{lim}.npz")
    n = n_full(set_name)
    X = np.full((n, d["rows"].shape[1]), np.nan)
    ok = np.zeros(n, bool)
    X[:len(d["ok"])], ok[:len(d["ok"])] = d["rows"], d["ok"]
    return X, ok


def metric(form, X_train_ok):
    """(transform, norm). Early fusion: identity and L-inf (F0-F2). Late fusion: every value but the
    last five z-scored on the given train rows, Euclidean (F9)."""
    if not is_late(form):
        return (lambda X: X), "inf"
    g = X_train_ok.shape[1] - 5
    mu, sd = X_train_ok[:, :g].mean(0), X_train_ok[:, :g].std(0) + 1e-12
    return (lambda X: np.hstack([(X[:, :g] - mu) / sd, X[:, g:]])), "l2"


# ---------------------------------------------------------------------------------------- stats
def auc(y, score):
    """Rank-based ROC AUC (ties averaged); nan when one class is empty."""
    from scipy.stats import rankdata
    y = np.asarray(y, bool)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(score)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _nan(x):
    return None if x is None or not np.isfinite(x) else float(x)


def comparison_pairs(forms):
    """(a, b) pairs for paired differences a - b: every form against F1 and F0, the GM spaces
    against the equal-dimension PCA controls, delivered against centred, RX against F9."""
    fs = set(forms)
    out = []
    for f in forms:
        for base in ("F1", "F0"):
            if f != base and base in fs and f not in ("F0", "F1"):
                out.append((f, base))
    for d in DIMS:
        for a, b in ((f"G{d}", f"P{d}"), (f"G{d}", f"S{d}"), (f"G{d}c", f"P{d}"),
                     (f"G{d}c", f"S{d}"), (f"C{d}", f"P{d}"), (f"C{d}", f"S{d}"),
                     (f"G{d}", f"G{d}c")):
            if a in fs and b in fs:
                out.append((a, b))
    for f in LATE:
        if f in fs and "F9" in fs:
            out.append((f, "F9"))
    for d in (4, 8):  # learned AMD_chem against the equal-dimension controls inside R_ext
        for a, b in ((f"RX{d}", f"RXP{d}"), (f"RX{d}", f"RXS{d}")):
            if a in fs and b in fs:
                out.append((a, b))
    return out


# -------------------------------------------------------------------------------------- analyze
def _elements(formula):
    from pymatgen.core import Composition
    return {str(e) for e in Composition(formula).elements}


def context():
    """Form-independent inputs: train formulas, n21 copy labels, relabel/noise pairing, and per-row
    element flags (He, Ne, Ar, Kr, Xe) for every set."""
    import pandas as pd
    from pymatgen.core import Composition
    df = pd.read_csv(MP20_DIR / "train.csv", index_col=0)
    tf = np.array([Composition(f).reduced_formula for f in df["pretty_formula"]])
    fair = pickle.load(open(DATA_DIR / "n14_copy_fair_v2_labels.pkl", "rb"))
    n21 = pickle.load(open(DATA_DIR / "n21" / "labels.pkl", "rb"))
    labels = {s: {"index": [int(i) for i in fair[s]["index"]], "formula": list(fair[s]["formula"]),
                  "copy": [bool(n21[(s, int(i))]["match"]) for i in fair[s]["index"]]}
              for s in b15.QUERY}
    rel = pickle.load(open(b15.OUT / "relabel.pkl", "rb"))
    noise_src = np.asarray(pickle.load(open(b15.N13 / "sets" / "train_noise_0.03.pkl", "rb"))
                           ["source_train_index"])
    cache: dict[str, set] = {}

    def els(f):
        if f not in cache:
            cache[f] = _elements(f)
        return cache[f]
    flags = {}  # set -> {element: bool array}
    train_els = [els(f) for f in tf]
    flags["train"] = {e: np.array([e in x for x in train_els]) for e in CHECK_ELEMENTS}
    for s in b15.QUERY:
        n = n_full(s)
        fl = {e: np.zeros(n, bool) for e in CHECK_ELEMENTS}
        for i, f in zip(labels[s]["index"], labels[s]["formula"]):
            for e in els(f) & set(CHECK_ELEMENTS):
                fl[e][i] = True
        flags[s] = fl
    flags["train_noise_0.03"] = {e: flags["train"][e][noise_src] for e in CHECK_ELEMENTS}
    rel_els = [{str(e) for e in s.composition.elements} for s in rel["structures"]]
    flags["relabel"] = {e: np.array([e in x for x in rel_els]) for e in CHECK_ELEMENTS}
    return {"tf": tf, "labels": labels, "test_index": np.asarray(rel["test_index"]),
            "noise_src": noise_src, "flags": flags}


def build_masks(forms, ctx, feat_dir, lim):
    ok = {s: None for s in SETS}
    not_ok = {}
    for f in forms:
        not_ok[f] = {}
        for s in SETS:
            o = rows(f, s, feat_dir, lim)[1]
            padded = f in NEW_FORMS and not (Path(feat_dir) / f / f"{s}.npz").exists()
            not_ok[f][s] = int((~o[:lim]).sum()) if padded else int((~o).sum())  # padding is not exclusion
            ok[s] = o.copy() if ok[s] is None else ok[s] & o
    krxe = {s: ctx["flags"][s]["Kr"] | ctx["flags"][s]["Xe"] for s in SETS}
    masks = {"primary": ok, "no_kr_xe": {s: ok[s] & ~krxe[s] for s in SETS}}
    excluded = {"by_element": {s: {e: int(ctx["flags"][s][e].sum()) for e in CHECK_ELEMENTS}
                               for s in SETS},
                "not_ok_by_form": not_ok}
    return masks, excluded


def mask_id(lim, M):
    h = hashlib.md5(json.dumps({"lim": lim}).encode())
    for s in SETS:
        h.update(np.packbits(M[s]).tobytes())
    return h.hexdigest()[:10]


def analyze_part(form, M, ctx, feat_dir, lim):
    """Per-row distances of one form under one mask (aligned across forms by the mask)."""
    t0 = time.time()
    Xt = rows(form, "train", feat_dir, lim)[0]
    mt = M["train"]
    T, norm = metric(form, Xt[mt])
    ridx = np.flatnonzero(mt)
    Rt = T(Xt[ridx])
    # relabelling vs 0.03 A noise
    Xte = rows(form, "test", feat_dir, lim)[0]
    Xr = rows(form, "relabel", feat_dir, lim)[0]
    ti = ctx["test_index"]
    mr = M["relabel"] & M["test"][ti]
    d_rel = b15.pair_dist(T(Xr[mr]), T(Xte[ti[mr]]), norm)
    Xn = rows(form, "train_noise_0.03", feat_dir, lim)[0]
    src = ctx["noise_src"]
    mn = M["train_noise_0.03"] & mt[src]
    d_noise = b15.pair_dist(T(Xn[mn]), T(Xt[src[mn]]), norm)
    # copy detection
    tf = ctx["tf"]
    by_formula: dict[str, list[int]] = {}
    for p, j in enumerate(ridx):
        by_formula.setdefault(tf[j], []).append(p)
    y, d_any, d_form, diff, qset = [], [], [], [], []
    for si, s in enumerate(b15.QUERY):
        Xq = rows(form, s, feat_dir, lim)[0]
        lab = ctx["labels"][s]
        keep = [(r, f, c) for r, f, c in zip(lab["index"], lab["formula"], lab["copy"]) if M[s][r]]
        if not keep:
            continue
        sel = np.array([r for r, _, _ in keep])
        Q = T(Xq[sel])
        d, i = b15.nn_dist(Q, Rt, norm)
        for q, (r, f, c) in enumerate(keep):
            cand = by_formula.get(f)
            if cand:
                dd = Rt[cand] - Q[q]
                dc = float((np.abs(dd).max(1) if norm == "inf" else np.linalg.norm(dd, axis=1)).min())
            else:
                dc = np.inf
            y.append(c); d_any.append(d[q]); d_form.append(dc)
            diff.append(tf[ridx[i[q]]] != f); qset.append(si)
    arrays = {"d_rel": d_rel, "d_noise": d_noise, "y": np.asarray(y, bool),
              "d_any": np.asarray(d_any, float), "d_form": np.asarray(d_form, float),
              "diff_formula": np.asarray(diff, bool), "query_set": np.asarray(qset, int)}
    return arrays, {"norm": norm, "seconds": round(time.time() - t0, 1)}


def point_metrics(a):
    y, da, dfm, dfo = a["y"], a["d_any"], a["d_form"], a["diff_formula"]
    res = {"relabel": {"n": int(len(a["d_rel"])), "n_noise": int(len(a["d_noise"])),
                       "median": _nan(np.median(a["d_rel"])) if len(a["d_rel"]) else None,
                       "noise003_median": _nan(np.median(a["d_noise"])) if len(a["d_noise"]) else None,
                       "auc_relabel_vs_noise003": _nan(auc(
                           np.r_[np.ones(len(a["d_rel"])), np.zeros(len(a["d_noise"]))],
                           np.r_[a["d_rel"], a["d_noise"]]))},
           "n_queries": int(len(y)), "n_copies": int(y.sum())}
    if len(y):
        big = np.nanmax(da[np.isfinite(da)]) * 10 if np.isfinite(da).any() else 1.0
        res["copy_auc_nn_any"] = _nan(auc(y, -np.minimum(da, big)))
        res["copy_auc_same_formula"] = _nan(auc(y, -np.minimum(dfm, big)))
        hf = np.isfinite(dfm)
        res["copy_auc_same_formula_filtered"] = _nan(auc(y[hf], -dfm[hf]))
        res["n_queries_with_same_formula_train"] = int(hf.sum())
        q5 = np.quantile(da, 0.05)
        close = da <= q5
        res["closest5pct"] = {"threshold": float(q5), "n": int(close.sum()),
                              "frac_different_formula": float(dfo[close].mean()),
                              "frac_copies": float(y[close].mean())}
    return res


BOOT_METRICS = ("auc_relabel", "copy_auc_nn_any", "copy_auc_same_formula",
                "copy_auc_same_formula_filtered")


def boot_metrics(a, n_boot, seed=0):
    """Bootstrap replicates of the AUCs. The resample indices depend only on the row counts and the
    seed, so every form under the same mask receives the same resamples (paired)."""
    rng = np.random.default_rng(seed)
    nr, nn, nq = len(a["d_rel"]), len(a["d_noise"]), len(a["y"])
    y, da, dfm = a["y"], a["d_any"], a["d_form"]
    big = np.nanmax(da[np.isfinite(da)]) * 10 if nq and np.isfinite(da).any() else 1.0
    s_any, s_form = -np.minimum(da, big), -np.minimum(dfm, big)
    hf = np.isfinite(dfm)
    out = np.full((n_boot, len(BOOT_METRICS)), np.nan)
    for b in range(n_boot):
        ir = rng.integers(0, nr, nr) if nr else np.zeros(0, int)
        inn = rng.integers(0, nn, nn) if nn else np.zeros(0, int)
        iq = rng.integers(0, nq, nq) if nq else np.zeros(0, int)
        if nr and nn:
            out[b, 0] = auc(np.r_[np.ones(nr), np.zeros(nn)], np.r_[a["d_rel"][ir], a["d_noise"][inn]])
        if nq:
            out[b, 1] = auc(y[iq], s_any[iq])
            out[b, 2] = auc(y[iq], s_form[iq])
            h = iq[hf[iq]]
            out[b, 3] = auc(y[h], -dfm[h])
    return out


def _ci(v):
    v = v[np.isfinite(v)]
    if not len(v):
        return None, None
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def analyze(forms, feat_dir, parts_dir, out, n_jobs, lim=None, n_boot=N_BOOT):
    from joblib import Parallel, delayed
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    forms = [f for f in ALL_FORMS if f in forms]
    t0 = time.time()
    ctx = context()
    masks, excluded = build_masks(forms, ctx, feat_dir, lim)
    parts_dir = Path(parts_dir)
    parts_dir.mkdir(parents=True, exist_ok=True)
    todo, mids = [], {}
    for mname, M in masks.items():
        mids[mname] = mask_id(lim, M)
        for f in forms:
            fp = parts_dir / f"{f}__{mname}__{mids[mname]}.npz"
            if not fp.exists():
                todo.append((f, mname, fp))
    print(f"[analyze] {len(forms)} forms x {len(masks)} masks, {len(todo)} parts to compute "
          f"(context {time.time()-t0:.0f}s)", flush=True)

    def run(f, mname, fp):
        arrays, info = analyze_part(f, masks[mname], ctx, feat_dir, lim)
        tmp = fp.with_suffix(".tmp.npz")
        np.savez(tmp, info=json.dumps(info), **arrays)
        tmp.rename(fp)
        return f"{f}/{mname} {info['seconds']}s"
    for msg in Parallel(n_jobs=min(n_jobs, max(1, len(todo))), batch_size=1)(
            delayed(run)(*t) for t in todo):
        print("  part", msg, flush=True)

    res = {"config": {"forms": forms, "lim": lim, "n_boot": n_boot, "bootstrap_seed": 0,
                      "labels": "n21 exhaustive", "k_early": b15.K, "lambda_early": 0.5,
                      "scale_early": "lc", "k_late": 40,
                      "metric": {f: ("z-scored graded dims (train, mask rows), Euclidean"
                                     if is_late(f) else "identity, L-inf") for f in forms},
                      "embeddings": {f: (EARLY[f] if f in EARLY else
                                         {"chem": list(late_chem(f)),
                                          "composition": LATE[f][1]} if f in LATE else "stored b15 rows")
                                     for f in forms},
                      "d_dependent_length": {f: d_dependent_length(f) for f in forms}},
           "excluded": excluded, "masks": {}}
    pairs = comparison_pairs(forms)
    for mname, M in masks.items():
        A = {}
        for f in forms:
            d = np.load(parts_dir / f"{f}__{mname}__{mids[mname]}.npz")
            A[f] = {k: d[k] for k in d.files if k != "info"}
            A[f]["info"] = json.loads(str(d["info"]))
        ref = forms[0]
        for f in forms:  # paired rows: identical labels and lengths under the common mask
            assert np.array_equal(A[f]["y"], A[ref]["y"]) and len(A[f]["d_rel"]) == len(A[ref]["d_rel"]) \
                and len(A[f]["d_noise"]) == len(A[ref]["d_noise"]), f
        boots = dict(zip(forms, Parallel(n_jobs=min(n_jobs, len(forms)))(
            delayed(boot_metrics)(A[f], n_boot) for f in forms)))
        fres = {}
        for f in forms:
            pm = point_metrics(A[f])
            pm["norm"] = A[f]["info"]["norm"]
            pm["ci95"] = {m: _ci(boots[f][:, j]) for j, m in enumerate(BOOT_METRICS)}
            fres[f] = pm
        pres = {}
        for a, b in pairs:
            pres[f"{a}-{b}"] = {}
            for j, m in enumerate(BOOT_METRICS):
                pa = _point(fres[a], m)
                pb = _point(fres[b], m)
                lo, hi = _ci(boots[a][:, j] - boots[b][:, j])
                pres[f"{a}-{b}"][m] = {"diff": None if pa is None or pb is None else pa - pb,
                                       "lo": lo, "hi": hi}
        res["masks"][mname] = {"mask_id": mids[mname],
                               "n_rows": {s: int(M[s].sum()) for s in SETS},
                               "forms": fres, "paired": pres}
        for f in forms:
            r = fres[f]
            print(f"[{mname}] {f:5s} relabel AUC {r['relabel']['auc_relabel_vs_noise003']} "
                  f"copy any {r.get('copy_auc_nn_any')} same-formula {r.get('copy_auc_same_formula')} "
                  f"n_q {r['n_queries']}", flush=True)
    res["config"]["wall_time_s"] = round(time.time() - t0, 1)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(f"wrote {out}", flush=True)


def _point(fr, m):
    if m == "auc_relabel":
        return fr["relabel"]["auc_relabel_vs_noise003"]
    return fr.get(m)


# ------------------------------------------------------------------------------------ hierarchy
TTYPES = ("a_distortion", "b_substitution", "c_double_substitution", "all")


def hierarchy(forms, feat_dir, parts_dir, out, n_jobs, lim=None, n_families=100, split="train",
              n_boot=N_BOOT):
    from joblib import Parallel, delayed
    import b15b_hierarchy as b15b
    import e8_hierarchy as e8
    from pymatgen.core.periodic_table import Element
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    forms = [f for f in ALL_FORMS if f in forms]
    t0 = time.time()
    records = e8.load_records(e8.DEFAULT_PARQUET_DIR, [split])
    fams = e8.select_families(records, n_families, max_sites=12, seed=23)
    seen = set()
    for r in records[:200000]:
        seen.update(int(x) for x in r["atomic_numbers"])
    pool = sorted({Element.from_Z(z).symbol for z in seen})
    del records
    trip = Parallel(n_jobs=n_jobs)(delayed(b15b.triplets_for_family)(f, 23 + i, pool)
                                   for i, f in enumerate(fams))
    T = [(fi, t[0], t[1], t[2], t[3]) for fi, ts in enumerate(trip) for t in ts]
    structs = [x for (_, _, a, b, c) in T for x in (a, b, c)]
    sig = hashlib.md5(json.dumps([split, n_families, len(T)] + [fam["record"]["material_id"]
                                                                for fam in fams]).encode()).hexdigest()[:10]
    print(f"[hierarchy] {len(fams)} families, {len(T)} triplets, {len(structs)} structures "
          f"({time.time()-t0:.0f}s)", flush=True)
    parts_dir = Path(parts_dir)
    parts_dir.mkdir(parents=True, exist_ok=True)
    fam_ids = np.array([t[0] for t in T])
    types = np.array([t[1] for t in T])
    dmid, dfar = {}, {}
    for f in forms:
        fp = parts_dir / f"{f}__{sig}.npz"
        if fp.exists():
            X = np.load(fp)["X"]
        else:
            t1 = time.time()
            X = b15b.featurise(f, structs, n_jobs) if f in BASELINES else featurise_list(f, structs, n_jobs)
            np.savez_compressed(fp.with_suffix(".tmp.npz"), X=X)
            fp.with_suffix(".tmp.npz").rename(fp)
            print(f"  featurised {f} ({time.time()-t1:.0f}s)", flush=True)
        Xt, okt = rows(f, "train", feat_dir, lim) if is_late(f) else (X, np.isfinite(X).all(1))
        Tf, norm = metric(f, Xt[okt])
        Z = Tf(X).reshape(len(T), 3, -1)
        dmid[f] = b15.pair_dist(Z[:, 0], Z[:, 1], norm)
        dfar[f] = b15.pair_dist(Z[:, 0], Z[:, 2], norm)
    ok = np.ones(len(T), bool)
    for f in forms:
        ok &= np.isfinite(dmid[f]) & np.isfinite(dfar[f])
    passed = {f: (dmid[f] < dfar[f]) & ok for f in forms}
    ufam = np.unique(fam_ids)
    fidx = np.searchsorted(ufam, fam_ids)
    rng = np.random.default_rng(0)
    picks = np.stack([np.bincount(rng.integers(0, len(ufam), len(ufam)), minlength=len(ufam))
                      for _ in range(n_boot)])  # one family resample set for every form
    res = {"config": {"forms": forms, "split": split, "n_families": len(fams), "n_triplets": len(T),
                      "near_far": "MatterVial global_mean (b15b.triplets_for_family)",
                      "n_boot": n_boot, "bootstrap": "families, seed 0, shared by all forms (paired)",
                      "lim": lim, "signature": sig},
           "n_triplets_valid_all_forms": int(ok.sum()), "forms": {}, "paired": {}}
    rates = {}
    for f in forms:
        res["forms"][f] = {}
        for tt in TTYPES:
            m = ok & ((types == tt) | (tt == "all"))
            tot = np.bincount(fidx[m], minlength=len(ufam)).astype(float)
            pas = np.bincount(fidx[m], weights=passed[f][m], minlength=len(ufam))
            with np.errstate(invalid="ignore", divide="ignore"):
                br = (picks @ pas) / (picks @ tot)
            rates[(f, tt)] = br
            lo, hi = _ci(br)
            res["forms"][f][tt] = {"pass_rate": float(pas.sum() / tot.sum()) if tot.sum() else None,
                                   "lo": lo, "hi": hi, "n": int(m.sum())}
        print(f, {k: v["pass_rate"] for k, v in res["forms"][f].items()}, flush=True)
    for a, b in comparison_pairs(forms):
        res["paired"][f"{a}-{b}"] = {}
        for tt in TTYPES:
            pa, pb = res["forms"][a][tt]["pass_rate"], res["forms"][b][tt]["pass_rate"]
            lo, hi = _ci(rates[(a, tt)] - rates[(b, tt)])
            res["paired"][f"{a}-{b}"][tt] = {"diff": None if pa is None or pb is None else pa - pb,
                                            "lo": lo, "hi": hi}
    res["config"]["wall_time_s"] = round(time.time() - t0, 1)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(f"wrote {out}", flush=True)


# ----------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="stage", required=True)
    f = sub.add_parser("featurize")
    f.add_argument("--form", required=True, choices=NEW_FORMS)
    f.add_argument("--sets", nargs="+", default=SETS, choices=SETS)
    f.add_argument("--n-jobs", type=int, default=32)
    f.add_argument("--limit", type=int, default=None)
    f.add_argument("--feat-dir", type=Path, default=FEAT_DIR)
    for name in ("analyze", "hierarchy"):
        a = sub.add_parser(name)
        a.add_argument("--forms", nargs="+", default=ALL_FORMS, choices=ALL_FORMS)
        a.add_argument("--n-jobs", type=int, default=24)
        a.add_argument("--lim", type=int, default=None,
                       help="read <set>_lim<N>.npz when the full file of a new form is missing")
        a.add_argument("--feat-dir", type=Path, default=FEAT_DIR)
        a.add_argument("--n-boot", type=int, default=N_BOOT)
        a.add_argument("--tag", default="", help="suffix of the default output names")
        a.add_argument("--out", type=Path, default=None)
        a.add_argument("--parts-dir", type=Path, default=None)
    h = sub.choices["hierarchy"]
    h.add_argument("--n-families", type=int, default=100)
    h.add_argument("--split", default="train", help="Alex-MP-20 split for the families (debug only)")
    args = ap.parse_args()
    if args.stage == "featurize":
        for s in args.sets:
            featurize(args.form, s, args.n_jobs, args.limit, args.feat_dir)
    elif args.stage == "analyze":
        analyze(args.forms, args.feat_dir,
                args.parts_dir or DATA_DIR / f"n15g_parts{args.tag}",
                args.out or DATA_DIR / f"n15g_formulations{args.tag}.json",
                args.n_jobs, args.lim, args.n_boot)
    else:
        hierarchy(args.forms, args.feat_dir,
                  args.parts_dir or DATA_DIR / f"n15g_hierarchy_parts{args.tag}",
                  args.out or DATA_DIR / f"n15g_hierarchy{args.tag}.json",
                  args.n_jobs, args.lim, args.n_families, args.split, args.n_boot)


if __name__ == "__main__":
    main()

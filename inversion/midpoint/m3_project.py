"""M3 strategy e (midpoint pilot): projection of the linear midpoint x_lin(t) onto realisable structures.

Rows: the 150 M3 rows (m2/m2_rows.csv order; target x_lin(t) = m3/xlin.npy, the L2 cache row).
Starts: polymorph rows: the M1 morph image at s* (M1 sstar[t]["s_geolat"]: the image of the chosen path closest
to x_lin(t) in the scale, geometric and lattice blocks) and the image at s = t (if different). Substitution rows:
the ordered M2 image at t (the M1 image carries virtual-crystal sites).
Refinement (from mp_project.py of the second implementation, superseded/agent2/): cell = lower-triangular Cholesky
factor of the metric (log-diagonal, 6 parameters) + P1 fractional coordinates (3N), species fixed, minimising the
std-normalised R_ext distance (common.rstd) to x_lin(t) on blocks s_geo, geo, s_lat, lat (common.GEOLAT).
L-BFGS-B with finite-difference gradients (step 1e-4), near-flat (volume / (a b c) < 0.1), collapsed or stretched cells (volume outside 0.5-2 x the start, an edge
below 0.5 d0 or above 4 x the longest start edge) rejected, and a penalty 10 (0.6 d0 - d_min)^2 below 0.6 d0 (d0 = smaller
endpoint minimum distance). The best point evaluated is kept (refinement never increases the objective).
Chemistry: species are then reassigned by greedy pair swaps (best improving swap per sweep) minimising the
std-normalised distance of the chemical block computed by the featuriser (R_ext encoder), i.e. featuriser scoring
of assignments within the fixed composition (that of the start; for polymorph rows it equals the composition
recovered from x_lin, which is recorded as comp_match_rec).
The search is local: the remaining distance is an upper bound on the realisability gap.
Output (midpoint/<out>/): proj.jsonl (one line per row and start; resumable), cif/row<r>_<start>.cif.
Test mode --endpoint-test: target R_ext(A) (M1 vecs[0]) with start A jittered by --jitter Angstrom.
Run (orb_env, CPU): python m3_project.py --n-jobs 32 [--rows 0,1,2] [--out m3/proj]
"""
from __future__ import annotations

import argparse
import json
import pickle
import time

import numpy as np
import pandas as pd

import common as C

W = 1.0 / C.rstd()[:182]
GL = C.GEOLAT
CHEM = np.arange(51, 101)
# No address-space limit: RLIMIT_AS (8 or 24 GB) made ordinary allocations fail (jobs 17174499, 17174576); the
# OOM of test job 17173785 came from near-flat cells, now rejected in refine_geolat.


def rvec_fast(s):
    """R_ext blocks 0..181 (no Gaussian block, which is ~90 % of the cost); identical to common.rvec there."""
    from x4_rext_select import Embedding, K, KL, structure_to_rep_late_fusion
    rep = structure_to_rep_late_fusion(
        s, k=K, k_lat=KL, embedding=Embedding("mattervial_pca"), embedding_composition=Embedding("mattervial_nmf"),
        embedding_composition_kwargs={"nmf_dim": 30}, geo_multiplicity_average=True, with_metadata=False,
        chem_sort_by_embedding=False, sigmas=[])
    return np.asarray(rep.vector(), float)


def to_L(p):
    return np.array([[np.exp(p[0]), 0, 0], [p[1], np.exp(p[2]), 0], [p[3], p[4], np.exp(p[5])]])


def from_struct(st):
    G = st.lattice.matrix @ st.lattice.matrix.T
    L = np.linalg.cholesky(G)
    return np.r_[np.log(L[0, 0]), L[1, 0], np.log(L[1, 1]), L[2, 0], L[2, 1], np.log(L[2, 2]),
                 (st.frac_coords % 1.0).ravel()]


def build(p, species):
    from pymatgen.core import Lattice, Structure
    return Structure(Lattice(to_L(p[:6])), species, p[6:].reshape(-1, 3) % 1.0)


def refine_geolat(st0, x, d0, maxiter=80):
    from scipy.optimize import minimize
    species = [s.specie for s in st0]
    best = {"f": np.inf, "p": None}

    def f(p):
        try:
            L = to_L(p[:6])
            ln = np.linalg.norm(L, axis=1)
            v = np.linalg.det(L)
            # reject near-flat, collapsed or stretched cells (the encoder's neighbour search explodes in memory:
            # job 17174589 reached 270 GB within a minute)
            if v / np.prod(ln) < 0.1 or not (0.5 * v0 < v < 2.0 * v0) or ln.min() < 0.5 * d0 or ln.max() > 4 * l0:
                return 1e6
            s = build(p, species)
            z = (rvec_fast(s) - x[:182]) * W
            v = float(np.sum(z[GL] ** 2))
            dm = C.min_dist(s)
        except Exception:
            return 1e6
        v += 10.0 * max(0.0, 0.6 * d0 - dm) ** 2
        if v < best["f"]:
            best.update(f=v, p=p.copy())
        return v

    p = from_struct(st0)
    v0, l0 = st0.lattice.volume, max(st0.lattice.abc)
    f0 = f(p)
    minimize(f, p, method="L-BFGS-B", options=dict(maxiter=maxiter, eps=1e-4, maxfun=maxiter * (len(p) + 1) * 2))
    if best["p"] is None:  # every evaluation failed: keep the start
        return st0.copy(), {"geolat_f0": f0, "geolat_f": f0}
    return build(best["p"], species), {"geolat_f0": f0, "geolat_f": best["f"]}


def chem_swap(st, x, max_sweeps=30):
    """Greedy pair swaps of unlike species minimising the standardised chemical-block distance."""
    def score(s):
        return float(np.sum(((rvec_fast(s) - x[:182]) * W)[CHEM] ** 2))
    st = st.copy()
    f0 = f = score(st)
    n_sw = 0
    for _ in range(max_sweeps):
        best = None
        for i in range(len(st)):
            for j in range(i + 1, len(st)):
                if st[i].specie == st[j].specie:
                    continue
                s2 = st.copy()
                a, b = s2[i].specie, s2[j].specie
                s2.replace(i, b)
                s2.replace(j, a)
                v = score(s2)
                if v < f - 1e-12 and (best is None or v < best[0]):
                    best = (v, s2)
        if best is None:
            break
        f, st = best
        n_sw += 1
    return st, {"chem_f0": f0, "chem_f": f, "n_swaps": n_sw}


def task(row, start, st0, x, d0, refs, outdir, comp_rec):
    from pymatgen.analysis.structure_matcher import FrameworkComparator, StructureMatcher
    import sys
    sys.path.insert(0, str(C.INV / "latent"))
    from l2_analyse import min_dist_ok
    t0 = time.time()
    st, info = refine_geolat(st0, x, d0)
    st, info2 = chem_swap(st, x)
    info.update(info2)
    xr = C.rvec(st)
    rec = dict(row=int(row), start=start, **info, t_s=time.time() - t0, min_dist=C.min_dist(st),
               valid=bool(min_dist_ok(st)), sg_001=C.sg_of(st, 0.01), sg_01=C.sg_of(st, 0.1),
               comp_match_rec=st.composition.reduced_formula == comp_rec)
    rec.update({f"start_{k}": v for k, v in C.block_dev(C.rvec(st0), x).items()})
    rec.update({f"final_{k}": v for k, v in C.block_dev(xr, x).items()})
    sm = StructureMatcher(primitive_cell=True, scale=False, attempt_supercell=True)
    fw = StructureMatcher(primitive_cell=True, scale=True, attempt_supercell=True, comparator=FrameworkComparator())
    for k, e in refs.items():
        rec[f"match_{k}"] = bool(sm.fit(e, st))
        if k in ("A", "B"):
            rec[f"framework_{k}"] = bool(fw.fit(e, st))
    (outdir / "cif").mkdir(parents=True, exist_ok=True)
    st.to(filename=str(outdir / "cif" / f"row{row}_{start}.cif"))
    return rec


def safe_task(*a):
    try:
        return task(*a)
    except BaseException as e:  # noqa: BLE001  (MemoryError under the address-space limit, encoder failures)
        return dict(row=int(a[0]), start=a[1], error=f"{type(e).__name__}: {str(e)[:200]}")


def main():
    from joblib import Parallel, delayed
    from pymatgen.core import Structure
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="all", help="all | polymorph | comma-separated M2/M3 rows")
    ap.add_argument("--out", default="m3/proj")
    ap.add_argument("--n-jobs", type=int, default=32)
    ap.add_argument("--endpoint-test", action="store_true")
    ap.add_argument("--jitter", type=float, default=0.05)
    args = ap.parse_args()
    out = C.HERE / args.out
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(C.HERE / "m2" / "m2_rows.csv")
    X = np.load(C.HERE / "m3" / "xlin.npy")
    images = {k: Structure.from_dict(v) for k, v in pickle.load(open(C.HERE / "m2" / "images.pkl", "rb")).items()}
    rows = (meta.row.tolist() if args.rows == "all" else meta[meta.kind == "polymorph"].row.tolist()
            if args.rows == "polymorph" else [int(r) for r in args.rows.split(",")])
    sys_path_comp()
    fp = out / "proj.jsonl"
    done = {(r["row"], r["start"]) for r in map(json.loads, open(fp))} if fp.exists() else set()
    tasks = []
    for r in rows:
        m = meta.iloc[r]
        pair = pickle.load(open(C.HERE / "m1" / "pairs" / f"{m.kind}_{int(m.pair)}.pkl", "rb"))
        img = lambda s: Structure.from_dict(pair["images"][round(float(s), 6)])  # noqa: E731
        A, B = img(0.0), img(1.0)
        refs = {"A": A, "B": B, "img_t": images[r]}
        d0 = min(C.min_dist(A), C.min_dist(B))
        if args.endpoint_test:
            st0 = A.copy()
            st0.perturb(args.jitter)
            starts = [("A_jit", st0, np.asarray(pair["vecs"][0.0], float))]
        elif m.kind == "polymorph":
            ss = float(pair["sstar"][float(m.t)]["s_geolat"])
            starts = [("sstar", img(ss), X[r])] + ([("img_t", img(m.t), X[r])] if not np.isclose(ss, m.t) else [])
        else:
            starts = [("img_t", images[r], X[r])]
        comp_rec = rec_formula(X[r], int(m.N_img))
        for name, st0, x in starts:
            if (r, name) not in done:
                tasks.append((r, name, st0, x, d0, refs, out, comp_rec))
    print(f"{len(tasks)} tasks", flush=True)
    with open(fp, "a") as fh:
        for rec in Parallel(n_jobs=args.n_jobs, return_as="generator_unordered", verbose=5)(
                delayed(safe_task)(*t) for t in tasks):
            fh.write(json.dumps(rec, default=float) + "\n")
            fh.flush()
    d = pd.DataFrame([json.loads(l) for l in open(fp)])
    print(d[["row", "start", "start_z_geolat", "final_z_geolat", "start_z_chem", "final_z_chem", "final_z_all",
             "sg_01", "valid", "match_img_t", "match_A", "match_B", "t_s"]].round(4).to_string())


_CR = {}


def sys_path_comp():
    import sys
    sys.path += [str(C.INV), str(C.INV / "common")]  # appended: xtaldist_inv/common must not shadow common.py


def rec_formula(x, n):
    """Reduced formula of the composition recovered from the composition block (as the decoder, N = n)."""
    from pymatgen.core import Composition
    if not _CR:
        from alexandria_dataset import load_element_embeddings
        from composition_recovery import CompositionRecovery
        from eval_pipeline import ELEMENT_LIST
        _, cdict = load_element_embeddings(None, pca_dim=None, embedding="mattervial_nmf")
        _CR["cr"], _CR["el"] = CompositionRecovery(cdict, ELEMENT_LIST[:89]), ELEMENT_LIST
    c = _CR["cr"].counts(x[C.BLOCKS["comp"]], n)
    return Composition({_CR["el"][j]: int(v) for j, v in enumerate(c) if v}).reduced_formula


if __name__ == "__main__":
    main()

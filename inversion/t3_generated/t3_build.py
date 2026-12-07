"""T3 (REFEREE_RISK_TESTS_20261126.md): encode novel crystals from published generators into a k = 50 R_ext cache.

Sources: xtaldist-dev/benchmarks/novelty_distance/data/n13_full/sets/gen_{mattergen,diffcsp,chemeleon}.pkl (5000 each).
Eligibility of a generated structure:
  - not a copy of an MP-20 training structure (data/n21/labels.pkl: 'match' empty and 'err' == 0);
  - ordered; all elements in the 89-element list of the cache;
  - primitive cell (pymatgen get_primitive_structure, tolerance 0.1) consistent with the symmetry analysis of
    the cache (SpacegroupAnalyzer(symprec=0.1).find_primitive has the same number of sites);
  - 2 <= N <= 20 sites in that primitive cell; minimum interatomic distance >= 0.5 A.
Pool: per generator and N, the eligible structures in random order (seed 0), at most POOL_PER_N.
The pool is checked for copies of Alex-MP-20 TRAINING structures (the decoder's training split; StructureMatcher
with pymatgen defaults against every training structure of the same reduced formula) and encoded.
Selection: per generator, round-robin over N = 2..20 in the pool order, skipping Alex-MP-20 copies and encoding
failures, until N_SEL rows (rows whose lattice block is not recoverable are kept and reported).

Encoding uses alexandria_dataset._compute_features_worker with the arguments of
scripts/submit_build_rext_k50_cache.sh (k 50, k_lat 50, chem_dim 40, pca_dim 40, mattervial_pca, composition
mattervial_nmf), on the same (cell, cartesian positions, Z) tuple that is written to the ground-truth parquet.

Stages (outputs under t3_generated/data/, each resumable or cheap):
  pool      eligibility + Alex-MP-20 copy check            -> pool.csv
  encode    features of every pool row (chunks of 50)      -> enc/chunk_XXXX.pkl
  select    final cache, parquet, row lists, row table     -> t3_cache.h5, t3_gt.parquet, sets/t3_<gen>_NXX.npy,
                                                              t3_rows.csv
  validate  re-encode test-split rows, compare with the stored test cache -> printed report
Run (orb_env, CPU): python t3_generated/t3_build.py <stage> --n-jobs 32 [--limit L (structures per set, tests)]
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
from collections import Counter, defaultdict
from math import gcd
from functools import reduce
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
HERE = Path(__file__).resolve().parent
INV = HERE.parent
ROOT = INV.parent
sys.path[:0] = [str(INV / "common"), str(ROOT / "xtaldist-dev" / "src")]
import alexandria_dataset as AD  # noqa: E402

ND = ROOT / "xtaldist-dev" / "benchmarks" / "novelty_distance" / "data"
GENS = ("mattergen", "diffcsp", "chemeleon")
TEST_CACHE = INV / "common/cache/test_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5"
RETR_INDEX = INV / "common/cache/retrieval_index_k50.pkl"
DATA = HERE / "data"
POOL_PER_N, N_SEL, NMIN, NMAX, DMIN = 40, 150, 2, 20, 0.5
K, KLAT, CHEM, PCA, EMB, EMBC = 50, 50, 40, 40, "mattervial_pca", "mattervial_nmf"
# Element list of AlexandriaDataset.__init__ (89 entries, fixed order; composition_histogram / assignment index)
ELEMENTS = [
    'H', 'He', 'Li', 'Be', 'B', 'C', 'N', 'O', 'F', 'Ne', 'Na', 'Mg', 'Al', 'Si', 'P', 'S', 'Cl', 'Ar',
    'K', 'Ca', 'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn', 'Ga', 'Ge', 'As', 'Se', 'Br', 'Kr',
    'Rb', 'Sr', 'Y', 'Zr', 'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd', 'In', 'Sn', 'Sb', 'Te', 'I', 'Xe',
    'Cs', 'Ba', 'La', 'Ce', 'Pr', 'Nd', 'Pm', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb', 'Lu', 'Hf',
    'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg', 'Tl', 'Pb', 'Bi', 'Po', 'At', 'Rn']
KEYS = ("r_vector", "amd_geom", "amd_chem", "amd_lat", "lattice_params", "pymatgen_prim_params", "wyckoff_hist",
        "chem_emb", "occupation", "sg", "count", "composition_histogram", "assignment_matrix")


def formula_key(zs):
    c = Counter(int(z) for z in zs)
    g = reduce(gcd, c.values())
    return tuple(sorted((z, n // g) for z, n in c.items()))


# ---------------------------------------------------------------- pool
def _eligible(args):
    gen, i, s = args
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    try:
        if not s.is_ordered:
            return dict(gen=gen, i=i, reason="disordered")
        if any(str(e) not in ELEMENTS for e in s.composition.elements):
            return dict(gen=gen, i=i, reason="element")
        p = s.get_primitive_structure(tolerance=0.1)
        if len(SpacegroupAnalyzer(p, symprec=0.1).find_primitive()) != len(p):
            return dict(gen=gen, i=i, reason="primitive_inconsistent")
        n = len(p)
        if not NMIN <= n <= NMAX:
            return dict(gen=gen, i=i, reason="N_range", N=n)
        dm = p.distance_matrix + np.eye(n) * 1e9
        if dm.min() < DMIN or min(p.lattice.abc) < DMIN:
            return dict(gen=gen, i=i, reason="min_distance", N=n)
        return dict(gen=gen, i=i, reason="ok", N=n, cell=p.lattice.matrix.tolist(), positions=p.cart_coords.tolist(),
                    atomic_numbers=[int(z) for z in p.atomic_numbers])
    except Exception as e:  # noqa: BLE001
        return dict(gen=gen, i=i, reason=f"error:{e}")


_TRAIN = {}


def _alex_copy(task):
    """task = (pool row, cell, positions, Z, list of (train row, cell, positions, Z)) -> list of matching train rows."""
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.core import Lattice, Structure
    j, cell, pos, z, cands = task
    q = Structure(Lattice(cell), z, pos, coords_are_cartesian=True)
    sm, hit = StructureMatcher(), []
    for t, c, p, zz in cands:
        try:
            if sm.fit(q, Structure(Lattice(np.array([list(v) for v in c])), list(zz),
                                   np.array([list(v) for v in p]), coords_are_cartesian=True)):
                hit.append(int(t))
        except Exception:  # noqa: BLE001
            pass
    return j, hit


def stage_pool(args):
    labels = pickle.load(open(ND / "n21" / "labels.pkl", "rb"))
    tasks, mp20 = [], Counter()
    for g in GENS:
        S = pickle.load(open(ND / "n13_full" / "sets" / f"gen_{g}.pkl", "rb"))["structures"]
        S = S[:args.limit] if args.limit else S
        for i, s in enumerate(S):
            lab = labels[(f"gen_{g}", i)]
            if lab["match"] or lab.get("err"):
                mp20[g] += 1
                continue
            tasks.append((g, i, s))
    print("MP-20 copies (or label errors) removed:", dict(mp20), flush=True)
    with Pool(args.n_jobs) as pool:
        res = pool.map(_eligible, tasks, chunksize=8)
    df = pd.DataFrame(res)
    print(df.groupby(["gen", "reason"]).size().unstack(0).fillna(0).astype(int).to_string(), flush=True)
    ok = df[df.reason == "ok"].copy()
    rng = np.random.default_rng(0)
    parts = []
    for (g, n), grp in ok.groupby(["gen", "N"], sort=True):
        parts.append(grp.iloc[rng.permutation(len(grp))[:POOL_PER_N]].assign(order=np.arange(min(len(grp), POOL_PER_N))))
    pool_df = pd.concat(parts, ignore_index=True)
    # Alex-MP-20 training copies
    tr = pd.read_parquet(INV / "data/alex_mp_20/train.parquet", columns=["positions", "cell", "atomic_numbers"])
    tr = tr[tr["atomic_numbers"].apply(len) >= 2].reset_index(drop=True)
    by = defaultdict(list)
    for t, z in enumerate(tr["atomic_numbers"]):
        by[formula_key(z)].append(t)
    ctasks = []
    for j, r in pool_df.iterrows():
        cand = by.get(formula_key(r.atomic_numbers), [])
        ctasks.append((j, r.cell, r.positions, r.atomic_numbers,
                       [(t, tr.at[t, "cell"], tr.at[t, "positions"], tr.at[t, "atomic_numbers"]) for t in cand]))
    pool_df["n_train_same_formula"] = [len(t[4]) for t in ctasks]
    with Pool(args.n_jobs) as pool:
        hits = dict(pool.imap_unordered(_alex_copy, ctasks, chunksize=2))
    pool_df["alex_train_match"] = [hits[j] for j in pool_df.index]
    pool_df["alex_copy"] = pool_df["alex_train_match"].apply(len) > 0
    DATA.mkdir(parents=True, exist_ok=True)
    pool_df.drop(columns=["reason"]).to_pickle(DATA / "pool.pkl")
    print(pool_df.groupby("gen").agg(pool=("i", "size"), alex_copy=("alex_copy", "sum"),
                                     same_formula=("n_train_same_formula", lambda x: int((x > 0).sum()))).to_string())


# ---------------------------------------------------------------- encode
def _init():
    _, element_dict = AD.load_element_embeddings(h5_path=None, pca_dim=PCA, embedding=EMB)
    _, comp_dict = AD.load_element_embeddings(None, pca_dim=None, embedding=EMBC)
    AD._worker_init(element_dict, K, KLAT, CHEM, PCA, EMB, EMBC, None, {e: i for i, e in enumerate(ELEMENTS)},
                    comp_dict)


def encode_tasks(tasks, n_jobs):
    """tasks: (idx, cell, cartesian positions, Z) as in the parquet. Returns {idx: tuple or error string}."""
    with Pool(n_jobs, initializer=_init) as pool:
        return {r[0]: (r[1:] if r[1] is not None else r[2])
                for r in pool.imap_unordered(AD._compute_features_worker, tasks, chunksize=1)}


def stage_encode(args):
    pool_df = pd.read_pickle(DATA / "pool.pkl")
    (DATA / "enc").mkdir(exist_ok=True)
    CH = 50
    for c0 in range(0, len(pool_df), CH):
        fp = DATA / "enc" / f"chunk_{c0 // CH:04d}.pkl"
        if fp.exists():
            continue
        sub = pool_df.iloc[c0:c0 + CH]
        out = encode_tasks([(j, r.cell, r.positions, r.atomic_numbers) for j, r in sub.iterrows()], args.n_jobs)
        pickle.dump(out, open(str(fp) + ".tmp", "wb"))
        Path(str(fp) + ".tmp").rename(fp)
        print(f"chunk {c0 // CH}: {sum(not isinstance(v, str) for v in out.values())}/{len(out)} encoded", flush=True)


# ---------------------------------------------------------------- select
def stage_select(args):
    pool_df = pd.read_pickle(DATA / "pool.pkl")
    enc = {}
    for fp in sorted((DATA / "enc").glob("chunk_*.pkl")):
        enc.update(pickle.load(open(fp, "rb")))
    assert len(enc) == len(pool_df), f"encode incomplete: {len(enc)}/{len(pool_df)}"
    pool_df["encoded"] = [not isinstance(enc[j], str) for j in pool_df.index]
    idx = pickle.load(open(RETR_INDEX, "rb"))
    ntype = {k: len(v[1]) for k, v in idx.items()}
    sel = []
    for g in GENS:
        q = {n: list(grp.sort_values("order").index) for n, grp in
             pool_df[(pool_df.gen == g) & ~pool_df.alex_copy & pool_df.encoded].groupby("N")}
        taken = []
        while len(taken) < args.n_sel and any(q.values()):
            for n in range(NMIN, NMAX + 1):
                if q.get(n) and len(taken) < args.n_sel:
                    taken.append(q[n].pop(0))
        sel += sorted(taken, key=lambda j: (pool_df.at[j, "N"], pool_df.at[j, "order"]))
    S = pool_df.loc[sel].reset_index().rename(columns={"index": "pool_row"})
    S["row"] = np.arange(len(S))
    with h5py.File(TEST_CACHE, "r") as f:
        spec = {k: (f[k].shape[1:], f[k].dtype) for k in list(KEYS) + ["cached"]}
    fp = DATA / "t3_cache.h5"
    with h5py.File(str(fp) + ".tmp", "w") as g:
        for k in KEYS:
            g.create_dataset(k, data=np.array([enc[j][KEYS.index(k)] for j in S.pool_row], dtype=spec[k][1]))
            assert g[k].shape[1:] == spec[k][0], k
        g.create_dataset("cached", data=np.ones(len(S), bool))
    Path(str(fp) + ".tmp").rename(fp)
    sg = np.array([int(enc[j][KEYS.index("sg")]) for j in S.pool_row])
    wh = np.rint([enc[j][KEYS.index("wyckoff_hist")] for j in S.pool_row]).astype(np.int16)
    S["sg"] = sg
    S["n_train_type"] = [ntype.get((int(a), b.tobytes()), 0) for a, b in zip(sg, wh)]
    S["type_seen"] = S.n_train_type > 0
    S["lattice_recovered"] = [bool(np.isfinite(enc[j][KEYS.index("lattice_params")]).all()) for j in S.pool_row]
    S["material_id"] = [f"{g}:{i}" for g, i in zip(S.gen, S.i)]
    S["formula"] = [formula_key(z) for z in S.atomic_numbers]
    S[["positions", "cell", "atomic_numbers", "material_id"]].to_parquet(DATA / "t3_gt.parquet")
    (DATA / "sets").mkdir(exist_ok=True)
    for g in GENS:
        for n in range(NMIN, NMAX + 1):
            np.save(DATA / "sets" / f"t3_{g}_N{n:02d}.npy", S.row[(S.gen == g) & (S.N == n)].to_numpy())
    S.drop(columns=["positions", "cell", "atomic_numbers"]).to_csv(DATA / "t3_rows.csv", index=False)
    print(S.groupby("gen").agg(rows=("row", "size"), seen_type=("type_seen", "sum"),
                               lattice=("lattice_recovered", "sum")).to_string())
    print(S.groupby(["gen", "N"]).size().unstack(0).fillna(0).astype(int).T.to_string())


# ---------------------------------------------------------------- validate
def stage_validate(args):
    df = pd.read_parquet(INV / "data/alex_mp_20/test.parquet", columns=["positions", "cell", "atomic_numbers"])
    df = df[df["atomic_numbers"].apply(len) >= 2].reset_index(drop=True)
    rows = np.sort(np.random.default_rng(0).choice(len(df), args.n_val, replace=False))
    out = encode_tasks([(int(i), df.at[i, "cell"], df.at[i, "positions"], df.at[i, "atomic_numbers"]) for i in rows],
                       args.n_jobs)
    worst = Counter()
    with h5py.File(TEST_CACHE, "r") as f:
        for i in rows:
            assert not isinstance(out[i], str), out[i]
            for k in KEYS:
                a = np.asarray(out[i][KEYS.index(k)], np.float64)
                b = np.asarray(f[k][i], np.float64)
                same_nan = np.array_equal(np.isnan(a), np.isnan(b))
                d = np.inf if not same_nan else (float(np.nanmax(np.abs(a - b))) if np.isfinite(a).any() else 0.0)
                worst[k] = max(worst[k], float(d))
    print(f"re-encoded {len(rows)} test rows; max |new - stored| per key:")
    for k in KEYS:
        print(f"  {k:24s} {worst[k]:.3g}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["pool", "encode", "select", "validate"])
    ap.add_argument("--n-jobs", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="structures per generated set (tests)")
    ap.add_argument("--n-sel", type=int, default=N_SEL)
    ap.add_argument("--n-val", type=int, default=20)
    ap.add_argument("--data", type=Path, default=None, help="output directory (default t3_generated/data)")
    args = ap.parse_args()
    global DATA
    if args.data:
        DATA = args.data
    {"pool": stage_pool, "encode": stage_encode, "select": stage_select, "validate": stage_validate}[args.stage](args)


if __name__ == "__main__":
    main()

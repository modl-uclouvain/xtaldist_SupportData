"""M2 (midpoint pilot): R_ext cache of the morph images at t = 0.25 / 0.5 / 0.75 (50 pairs -> 150 rows).

Images come from the M1 pair pickles (chosen same-size path). Polymorph images are used as they are.
Substitution images carry virtual-crystal sites in M1; the parquet format holds one element per site, so the M2
image is ordered: round(t n_sub) of the n_sub substituted sites carry B's element, the subset chosen to maximise
the space group number at symprec 0.1 (ties: first subset in lexicographic order; all subsets enumerated when
C(n_sub, k) <= 1000, otherwise the first 1000).
Each image is written as its primitive cell (pymatgen get_primitive_structure, tolerance 0.1, Niggli reduced) and
encoded with alexandria_dataset._compute_features_worker exactly as the test cache (t3_build.encode_tasks), so the
labels (count, sg, wyckoff_hist, composition, assignment) are those of the image.

Outputs (midpoint/m2/): m2_cache.h5, m2_gt.parquet, m2_rows.csv, sets/m2_c<j>.npy (25 cells of 6 rows, kinds and
t mixed), sets/m2_all.npy, images.pkl {row: Structure dict of the ordered image}.
Stages: build (CPU, --n-jobs), validate (re-encode test rows against the stored test cache, as T3).
Run (orb_env, CPU): python m2_build.py build --n-jobs 16 ; python m2_build.py validate --n-jobs 16
"""
from __future__ import annotations

import argparse
import itertools
import pickle
import sys
from math import comb
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "t3_generated")]
import common as C  # noqa: E402

OUT = HERE / "m2"
N_CELLS = 25


def ordered_sub_image(im, za, zb, t):
    """Ordered image: round(t n) of the substituted sites -> element zb, subset maximising the space group."""
    from pymatgen.core import Element, Structure
    sites = [i for i, s in enumerate(im) if not s.is_ordered or s.specie.Z in (za, zb)]
    n = len(sites)
    k = int(np.floor(t * n + 0.5))
    base = [Element.from_Z(za) if i in sites else im[i].specie for i in range(len(im))]
    best = None
    for sub in itertools.islice(itertools.combinations(sites, k), 1000):
        sp = [Element.from_Z(zb) if i in sub else base[i] for i in range(len(im))]
        s = Structure(im.lattice, sp, im.frac_coords)
        g = C.sg_of(s, 0.1) or 0
        if best is None or g > best[0]:
            best = (g, s)
    return best[1], k / n if n else np.nan, comb(n, k)


def stage_build(args):
    import t3_build as T3
    OUT.mkdir(exist_ok=True)
    rows, structs, tasks = [], {}, []
    for fp in sorted((HERE / "m1" / "pairs").glob("*.pkl"), key=lambda p: (p.stem.split("_")[0] != "polymorph",
                                                                            int(p.stem.split("_")[1]))):
        r = pickle.load(open(fp, "rb"))
        p = r["pair"]
        from pymatgen.core import Element, Structure
        for t in C.TS:
            im = Structure.from_dict(r["images"][t])
            frac_sub, n_sets = np.nan, 1
            if p["kind"] == "substitution":
                a, b = p["label"].split("->")
                im, frac_sub, n_sets = ordered_sub_image(im, Element(a).Z, Element(b).Z, t)
            prim = C.primitive(im)
            row = len(rows)
            structs[row] = prim.as_dict()
            rows.append(dict(row=row, kind=p["kind"], pair=p["pair"], t=t, A=p["A"], B=p["B"], label=p["label"],
                             N_pair=p["N"], sg_A=p["sg_A"], sg_B=p["sg_B"], N_img=len(prim),
                             sg_img_0p01=C.sg_of(prim, 0.01), sg_img_0p1=C.sg_of(prim, 0.1),
                             x_sub=frac_sub, n_sub_subsets=n_sets, material_id=f"{p['kind'][:3]}{p['pair']}_t{t}"))
            tasks.append((row, prim.lattice.matrix.tolist(), prim.cart_coords.tolist(),
                          [int(s.specie.Z) for s in prim]))
    if args.limit:
        tasks = tasks[:args.limit]
    enc = T3.encode_tasks(tasks, args.n_jobs)
    bad = {k: v for k, v in enc.items() if isinstance(v, str)}
    assert not bad, bad
    meta = pd.DataFrame(rows).iloc[:len(tasks)]
    with h5py.File(T3.TEST_CACHE, "r") as f:
        spec = {k: (f[k].shape[1:], f[k].dtype) for k in list(T3.KEYS) + ["cached"]}
    fp = OUT / ("m2_cache.h5" if not args.limit else "m2_cache_test.h5")
    with h5py.File(str(fp) + ".tmp", "w") as g:
        for k in T3.KEYS:
            g.create_dataset(k, data=np.array([enc[j][T3.KEYS.index(k)] for j in meta.row], dtype=spec[k][1]))
            assert g[k].shape[1:] == spec[k][0], k
        g.create_dataset("cached", data=np.ones(len(meta), bool))
    Path(str(fp) + ".tmp").rename(fp)
    lp = np.array([enc[j][T3.KEYS.index("lattice_params")] for j in meta.row])
    meta["lattice_recovered"] = np.isfinite(lp).all(1)
    meta["label_sg"] = [int(enc[j][T3.KEYS.index("sg")]) for j in meta.row]
    meta["label_count"] = [int(enc[j][T3.KEYS.index("count")]) for j in meta.row]
    # encoder against the M1 featurisation of the same structure (polymorph images are unchanged)
    dmax = []
    for _, m in meta.iterrows():
        from pymatgen.core import Structure
        v = C.rvec(Structure.from_dict(structs[m.row])) if m.kind == "polymorph" else None
        dmax.append(float(np.abs(v - enc[m.row][T3.KEYS.index("r_vector")]).max()) if v is not None else np.nan)
    meta["enc_vs_rvec_linf"] = dmax
    if args.limit:
        print(meta.to_string())
        return
    gt = pd.DataFrame({"positions": [t[2] for t in tasks], "cell": [t[1] for t in tasks],
                       "atomic_numbers": [t[3] for t in tasks], "material_id": meta.material_id.tolist()})
    gt.to_parquet(OUT / "m2_gt.parquet")
    pickle.dump(structs, open(OUT / "images.pkl", "wb"))
    meta.to_csv(OUT / "m2_rows.csv", index=False)
    (OUT / "sets").mkdir(exist_ok=True)
    for j in range(N_CELLS):
        np.save(OUT / "sets" / f"m2_c{j}.npy", meta.row.to_numpy()[j::N_CELLS])
    np.save(OUT / "sets" / "m2_all.npy", meta.row.to_numpy())
    assert (pd.Series([len(t[3]) for t in tasks]) >= 2).all()  # the decoder drops parquet rows with < 2 atoms
    print(meta.groupby("kind")[["lattice_recovered", "enc_vs_rvec_linf"]].agg(["mean", "max"]).to_string())
    print(meta.groupby(["kind", "t"]).apply(lambda g: (g.label_sg <= 2).mean()).rename("P1/P-1 frac").to_string())
    print("label count == pair N:", (meta.label_count == meta.N_pair).mean())


def stage_validate(args):
    import t3_build as T3
    T3.stage_validate(argparse.Namespace(n_val=args.n_val, n_jobs=args.n_jobs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["build", "validate"])
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="encode only the first rows; writes m2_cache_test.h5")
    ap.add_argument("--n-val", type=int, default=5)
    args = ap.parse_args()
    {"build": stage_build, "validate": stage_validate}[args.stage](args)


if __name__ == "__main__":
    main()

"""I-a (COMPUTE_PLAN_20261121.md): fraction of test structures whose recovered lattice equals the
true primitive lattice up to a change of basis.

recovered  `lattice_params` of the cache (fitted from AMD_lat, arbitrary basis; NaN if not recovered)
true       `pymatgen_prim_params` of the same cache row
match      pymatgen Lattice.find_mapping(true, ltol, atol) is not None, at (0.01, 1 deg) and (0.05, 3 deg)

Run (orb_env, CPU):  python check_lattice_recovery.py --n-jobs 16  ->  lattice_recovery_test.json
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from joblib import Parallel, delayed

INV = Path(__file__).resolve().parents[2]
CACHES = {
    "k200_klat200_v20261117": INV / "cache/test_full_mattervial_pca_d40_k200_klat200_compmattervial_v20261117_cache.h5",
    "k50_klat50": INV / "common/cache/test_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5",
}
TOLS = [(0.01, 1.0), (0.05, 3.0)]


def match(l, p):
    from pymatgen.core import Lattice
    if not (np.isfinite(l).all() and np.isfinite(p).all()):
        return [None] * len(TOLS)
    A, B = Lattice.from_parameters(*l), Lattice.from_parameters(*p)
    return [A.find_mapping(B, ltol=lt, atol=at) is not None for lt, at in TOLS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=16)
    args = ap.parse_args()
    out_fp = Path(__file__).with_name("lattice_recovery_test.json")
    if out_fp.exists():
        raise FileExistsError(out_fp)
    out = {"tolerances": TOLS}
    for name, path in CACHES.items():
        with h5py.File(path, "r") as f:
            L, P = f["lattice_params"][:], f["pymatgen_prim_params"][:]
            cnt = f["count"][:]
        res = Parallel(n_jobs=args.n_jobs, batch_size=256)(delayed(match)(l, p) for l, p in zip(L, P))
        rec = np.isfinite(L).all(1)
        r = {"n_rows": int(len(L)), "n_recovered": int(rec.sum()), "frac_recovered": float(rec.mean())}
        for t, (lt, at) in enumerate(TOLS):
            m = np.array([x[t] is True for x in res])
            r[f"ltol{lt}_atol{at}"] = {
                "n_correct": int(m.sum()), "frac_correct_of_all": float(m.mean()),
                "frac_correct_of_recovered": float(m[rec].mean()),
                "n_recovered_but_wrong": int((rec & ~m).sum()),
                "frac_correct_by_count": {int(n): float(m[cnt == n].mean()) for n in np.unique(cnt)}}
        out[name] = r
        print(name, json.dumps({k: v for k, v in r.items()}, default=str)[:400], flush=True)
    out_fp.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

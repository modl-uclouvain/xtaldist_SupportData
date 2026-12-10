"""Recompute the cached cell (lattice_params) of the 950 evaluation rows with the 2026-12-07 recover_lattice
(G.-M. Rignanese's revision, ported into xtaldist-dev/src/xtaldist/lattice.py), from R alone: the lattice block
lc_lat * AMD_lat (r_vector[102:152] times r_vector[101]) and volume lc_lat**3, as stored in the cache (float32).
Acceptance rule as the cache builder (residual < 1e-3 * shortest length), else NaN.
The true structure is used only to score the result (pymatgen find_mapping, ltol 1e-2, atol 0.5 deg).
Output: one JSON line per row in <out>.jsonl (resumable: rows already written are skipped).
Usage: python recompute_lattice.py <out.jsonl> [n_jobs] [--rows-glob G] [--cache H5] [--gt PARQUET]
Defaults: the 950 evaluation rows of the Alex-MP-20 test cache. The truth columns written here (old_true, new_true,
material_id) look the structure up by parquet position, which is valid for T3 but not for the Alex-MP-20 cache; the
scoring used downstream is score_and_select.py, which looks structures up by material_id.
"""
import argparse
import glob, json, os, sys, time
import h5py, numpy as np, pandas as pd
from joblib import Parallel, delayed
from pymatgen.core import Lattice, Structure
from xtaldist.lattice import lattice_amd, primitive_lattice, recover_lattice, InsufficientSpectrumError
sys.path.insert(0, "common")
from lattice_recovery import lattice_params_from_cell

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("n_jobs", nargs="?", type=int, default=1)
ap.add_argument("--rows-glob", default="final_cc/rows/eval_c*.npy")
ap.add_argument("--cache", default="common/cache/test_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5")
ap.add_argument("--gt", default="data/alex_mp_20/test.parquet")
A = ap.parse_args()
CACHE, OUT, NJ = A.cache, A.out, A.n_jobs
rows = np.sort(np.concatenate([np.load(p) for p in sorted(glob.glob(A.rows_glob))]))
with h5py.File(CACHE, "r") as f:
    R = f["r_vector"][rows].astype(np.float64)
    old = f["lattice_params"][rows].astype(np.float64)
    assert np.allclose(R[:, 102:152], f["amd_lat"][rows], atol=1e-6), "lattice block layout"
gt = pd.read_parquet(A.gt)
done = {json.loads(l)["row"] for l in open(OUT)} if os.path.exists(OUT) else set()


def same(c1, c2):
    return Lattice(c1).find_mapping(Lattice(c2), ltol=1e-2, atol=0.5) is not None


def one(i):
    row = int(rows[i]); lc = R[i, 101]; t = lc * R[i, 102:152]
    out = {"row": row, "old_finite": bool(np.isfinite(old[i]).all()), "old": old[i].tolist()}
    t0 = time.time()
    try:
        cell, res = recover_lattice(t, volume=lc ** 3)
        ok = bool(res < 1e-3 * t[0])
    except InsufficientSpectrumError:
        cell, res, ok = None, float("nan"), False
    out.update(residual=float(res), new_ok=ok, seconds=round(time.time() - t0, 2),
               new=lattice_params_from_cell(cell).tolist() if ok else [float("nan")] * 6)
    x = gt.iloc[row]
    s = Structure(Lattice(np.array([list(v) for v in x["cell"]])), np.array(x["atomic_numbers"]),
                  np.array([list(v) for v in x["positions"]]), coords_are_cartesian=True)
    prim = primitive_lattice(np.array(s.lattice.matrix), np.mod(s.frac_coords, 1), [str(e.specie) for e in s], tol=1e-4)
    abc = sorted(Lattice(prim).abc)
    out.update(material_id=str(x["material_id"]), c_over_a=abc[2] / abc[0],
               old_true=bool(out["old_finite"] and same(Lattice.from_parameters(*old[i]).matrix, prim)),
               new_true=bool(ok and same(Lattice.from_parameters(*out["new"]).matrix, prim)),
               old_new_same=bool(ok and out["old_finite"] and same(Lattice.from_parameters(*old[i]).matrix,
                                                                       Lattice.from_parameters(*out["new"]).matrix)),
               param_maxdiff=float(np.max(np.abs(np.array(out["new"]) - old[i]))) if ok and out["old_finite"] else None)
    return out


todo = [i for i in range(len(rows)) if int(rows[i]) not in done]
print(f"{len(rows)} rows, {len(todo)} to do, {NJ} workers", flush=True)
with open(OUT, "a") as fh:
    for k in range(0, len(todo), 320):  # chunks of 320, flushed (resumable)
        for r in Parallel(n_jobs=NJ)(delayed(one)(i) for i in todo[k:k + 320]):
            fh.write(json.dumps(r) + "\n")
        fh.flush(); print(f"{min(k + 320, len(todo))}/{len(todo)}", flush=True)
d = pd.read_json(OUT, lines=True)
print("old finite", int(d.old_finite.sum()), "| new ok", int(d.new_ok.sum()), "| old true", int(d.old_true.sum()),
      "| new true", int(d.new_true.sum()), "| old/new same lattice (both finite)", int(d.old_new_same.sum()))
print("param max diff on same-lattice rows: quantiles",
      d.loc[d.old_new_same, "param_maxdiff"].quantile([0.5, 0.9, 0.99, 1.0]).round(6).to_dict())

"""D3 (COMPUTE_PLAN_20261121.md, D1 follow-up): basin of the true geometry and a retrieval initialiser.

Rows: the D1 rows (134 coords failures + 30 controls), true Wyckoff candidate, pipeline cell (as in D1).
The true free Wyckoff parameters are read from the ground truth (spglib conventional standard cell,
symmetrised orbits; each value is checked by rebuilding the orbit from the database expression). The geometric
fit is species-blind, so orbits with the same letter are paired arbitrarily.

  (i)   exact     : geometric residual of the true parameters at the true and at the pipeline cell
  (ii)  true_seed : L-BFGS polish from the true parameters (residual, framework match, S2 chemistry + full match)
  (iii) basin     : polish from true + N(0, sigma^2) (periodic), sigma in SIGMAS, N_PER samples each
  (iv)  retrieval : polish from the parameters of the N_NB training structures with the same space group and
                    Wyckoff histogram, nearest in AMD_geom (L2 on the R_ext AMD_geom block)
(iii) gives the accuracy an initialiser needs; (iv) is a training-free initialiser built from that requirement.

Run (orb_env, CPU): python d3_basin.py --n-jobs 32 [--limit 2]  -> d3_basin.jsonl (resumable)
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import d1_fit as d1

import sys as _sys
_sys.path.insert(0, str(d1.INV / "coord_diffusion"))

SIGMAS = [0.02, 0.05, 0.1, 0.2]
N_PER = 6
N_NB = 8
TRAIN_CACHE = d1.CACHE.parent / d1.CACHE.name.replace("test_", "train_")


def extract_fp(s, sg, orbit_specs, ro):
    """Free parameters of s in the orbit order of orbit_specs, and its conventional (ITA standard) lattice.
    Uses coord_diffusion/wyckoff_params.py (spglib refined cell, origin-shift fallback, orbit rebuild check)."""
    from wyckoff_params import params_for_orbit_specs, structure_free_params
    lat, orbits = structure_free_params(s, sg)
    return params_for_orbit_specs(orbits, orbit_specs), lat


def run_row(rec, gt_dict, nb_dicts):
    import h5py
    import reconstruct_optimize as ro
    import eval_pipeline_pruned as ep
    from jax_polish import jax_polish_wyckoff
    from alexandria_dataset import load_element_embeddings
    from composition_recovery import CompositionRecovery
    from eval_pipeline import ELEMENT_LIST
    from pymatgen.analysis.structure_matcher import StructureMatcher, FrameworkComparator
    from pymatgen.core import Lattice, Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    row, n = rec["row"], rec["n"]
    gt = Structure.from_dict(gt_dict)
    sm = StructureMatcher(primitive_cell=True, scale=False, attempt_supercell=True)
    sm_fw = StructureMatcher(primitive_cell=True, scale=False, attempt_supercell=True, comparator=FrameworkComparator())
    st = pickle.load(open(d1.STAGES / f"N{n:02d}" / "state" / f"{row}.pkl", "rb"))
    with h5py.File(d1.CACHE, "r") as f:
        r_vec = f["r_vector"][row].astype(np.float64)
        true_sg, true_n = int(f["sg"][row]), int(f["count"][row])
        true_w = np.rint(f["wyckoff_hist"][row]).astype(np.int32)
        rec_prim = f["lattice_params"][row].astype(float)
    cands, _ = st["wyckoff"]
    ci = next(i for i, c in enumerate(cands) if c["n"] == true_n and c["sg"] == true_sg
              and np.array_equal(c["wyckoff_hist"], true_w))
    lat = st["lattice"].get(true_sg, (None, None))[0]
    if rec["reclat_used"]:
        sga = SpacegroupAnalyzer(Structure(Lattice.from_parameters(*rec_prim), ["H"], [[0, 0, 0]]), symprec=0.01)
        lat = np.array(sga.get_conventional_standard_structure().lattice.parameters, float)
    geom_t, chem_t, _, _, _ = ep.extract_amd_targets(r_vec, k=d1.K, k_lat=d1.KLAT)
    tm = st["transport"][ci]["transport_matrix"]
    orbit_specs = ep.build_orbit_specs(true_sg, cands[ci]["wyckoff_hist"], tm, 89)
    _, bounds, n_free = ro.get_free_param_info(true_sg, orbit_specs)
    out = {"row": row, "n": n, "group": rec["group"], "n_free": n_free, "sg": true_sg}

    def ev(p, L):
        try:
            s = ro.build_conventional_structure(true_sg, L, orbit_specs, list(p))
            a = ro.fast_amd_normalized(s.cart_coords, ro.lattice_params_to_cell(L), k=d1.K)
            return float(np.max(np.abs(a - geom_t[:d1.K]))), s
        except Exception:
            return None, None

    def polish(p0):
        p = np.asarray(p0) if n_free == 0 else np.asarray(
            jax_polish_wyckoff(true_sg, lat, orbit_specs, geom_t, np.asarray(p0), bounds, k=d1.K, maxiter=250,
                               wyckoff_db=ro.WYCKOFF_DB))
        linf, s = ev(p, lat)
        fw = False
        if s is not None:
            try:
                fw = bool(sm_fw.fit(gt, s))
            except Exception:
                pass
        return {"linf": linf, "fw": fw}, p, s

    try:
        fp_true, lat_true = extract_fp(gt, true_sg, orbit_specs, ro)
    except Exception as exc:
        out["error"] = f"extract: {exc}"[:300]
        return out
    out["linf_true_at_true_cell"] = ev(fp_true, lat_true)[0]
    out["linf_true_at_pipe_cell"] = ev(fp_true, lat)[0]
    out["cell_rel_err"] = float(np.max(np.abs(np.asarray(lat[:3]) / lat_true[:3] - 1)))
    r, _, s = polish(fp_true)
    if s is not None:
        _, element_dict = load_element_embeddings(embedding="mattervial_pca", pca_dim=15)
        _, comp_dict = load_element_embeddings(None, pca_dim=None, embedding="mattervial_nmf")
        comp = CompositionRecovery(comp_dict, ELEMENT_LIST[:89]).counts(r_vec[d1.COMP_SLICE], int(st["nsg"][0][0]))
        try:
            cs = ro.optimize_chemistry_exact(s, orbit_specs, chem_t, comp, element_dict, k=d1.K,
                                             transport_matrix=tm, num_elements=89, featuriser_scoring=True)
            r["sm"] = bool(sm.fit(gt, cs))
        except Exception as exc:
            r["chem_error"] = str(exc)[:200]
    out["true_seed"] = r
    if n_free:
        rng = np.random.default_rng(0)
        out["basin"] = {str(sg_): [polish((fp_true + sg_ * rng.standard_normal(n_free)) % 1.0)[0] for _ in range(N_PER)]
                        for sg_ in SIGMAS}
        retr = []
        for nb in nb_dicts:
            try:
                fp_nb, _ = extract_fp(Structure.from_dict(nb["struct"]), true_sg, orbit_specs, ro)
            except Exception as exc:
                retr.append({"nb_row": nb["row"], "error": str(exc)[:100]})
                continue
            res = polish(fp_nb)[0]
            res.update(nb_row=nb["row"], nb_dist=nb["dist"], seed_dist=float(np.abs(((fp_nb - fp_true) + .5) % 1 - .5).max()))
            retr.append(res)
        out["retrieval"] = retr
    return out


def main():
    import h5py
    import pandas as pd
    from pymatgen.core import Structure
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=32)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--inp", default="d1_fit.jsonl")
    ap.add_argument("--out", default="d3_basin.jsonl")
    ap.add_argument("--rows", type=int, nargs="+", help="run only these rows (test)")
    args = ap.parse_args()
    recs = [json.loads(l) for l in open(d1.HERE / args.inp)]
    recs = [r for r in recs if "error" not in r]
    recs.sort(key=lambda r: -r["n"])
    if args.rows:
        recs = [r for r in recs if r["row"] in args.rows]
    if args.limit:
        recs = recs[-args.limit:]
    fp = d1.HERE / args.out
    done = {json.loads(l)["row"] for l in open(fp)} if fp.exists() else set()
    recs = [r for r in recs if r["row"] not in done]
    print(f"{len(recs)} rows to run", flush=True)

    with h5py.File(d1.CACHE, "r") as f:
        te_sg, te_w, te_g = f["sg"][:], np.rint(f["wyckoff_hist"][:]).astype(np.int32), f["r_vector"][:, 1:1 + d1.K]
    with h5py.File(TRAIN_CACHE, "r") as f:
        tr_sg, tr_w, tr_g = f["sg"][:], np.rint(f["wyckoff_hist"][:]).astype(np.int32), f["r_vector"][:, 1:1 + d1.K]
    nbs = {}
    for r in recs:
        i = r["row"]
        idx = np.where((tr_sg == te_sg[i]) & np.all(tr_w == te_w[i], axis=1))[0]
        d = np.linalg.norm(tr_g[idx] - te_g[i], axis=1)
        o = np.argsort(d)[:N_NB]
        nbs[i] = (list(zip(idx[o].tolist(), d[o].tolist())), len(idx))
    def frame(split):
        df = pd.read_parquet(d1.INV / "data" / "alex_mp_20" / f"{split}.parquet",
                             columns=["positions", "cell", "atomic_numbers"])
        return df[df["atomic_numbers"].apply(len) >= 2].reset_index(drop=True)
    te, tr = frame("test"), frame("train")

    def sd(df, i):
        x = df.iloc[i]
        return Structure(np.vstack(x["cell"]).astype(float), [int(z) for z in x["atomic_numbers"]],
                         np.vstack(x["positions"]).astype(float), coords_are_cartesian=True).as_dict()

    with ProcessPoolExecutor(args.n_jobs) as ex, open(fp, "a") as fh:
        futs = {}
        for r in recs:
            nb_list = [{"row": j, "dist": dj, "struct": sd(tr, j)} for j, dj in nbs[r["row"]][0]]
            futs[ex.submit(run_row, r, sd(te, r["row"]), nb_list)] = (r["row"], nbs[r["row"]][1])
        for fut in as_completed(futs):
            row, n_same = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:
                res = {"row": row, "error": repr(exc)[:300]}
            res["n_train_same_sg_wyckoff"] = n_same
            fh.write(json.dumps(res) + "\n")
            fh.flush()
            print(f"row {row} done", flush=True)


if __name__ == "__main__":
    main()

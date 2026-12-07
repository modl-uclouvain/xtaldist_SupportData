"""D1 (COMPUTE_PLAN_20261121.md, 2026-11-25): coordinate-fit failures of the correct Wyckoff candidate.

Rows: the "coords" failures of the S2 run (pipeline_results_paper_k50_s2fulltest; the true candidate is
selected but its geometric AMD residual is >= 1e-3) plus 30 successes with the true candidate selected
(control, seed 0). Inputs are the cached k = 50 stage outputs (recovered composition and cell), as in the
pipeline.

For the true candidate the coordinate fit is rerun and every local minimum is kept (the Tier-1 best and
each L-BFGS polish restart), not only the lowest geometric residual:
  wide   pipeline setting (--wide_search: n_random x4 cap 3200, n_restarts x3 cap 36, polish forced)
  x10    n_random x10 (cap 8000), n_restarts x10 (cap 120)
Per minimum: geometric AMD residual (L-inf, MSE), framework match with the target (StructureMatcher,
species ignored). For the 10 lowest-MSE minima and every framework-matching one: chemistry assignment
(featuriser scoring, S2), AMD_chem residual against R_ext (_compute_amd_chem_loss), full StructureMatcher
match. AMD_chem is piecewise constant in the coordinates (it depends on them only through the neighbour
order), so it enters as a criterion among minima, not in the gradient step.

Questions: (a) does a larger search budget reach the true geometry (any minimum matches)? (b) when a
matching minimum exists, does the AMD_chem residual (or a combination with the geometric residual)
select it where the geometric residual alone does not?

Run (orb_env, CPU): python d1_fit.py --n-jobs 32 [--limit 3]   -> d1_fit.jsonl (one line per row, resumable)
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
INV = HERE.parents[1]
sys.path[:0] = [str(INV), str(INV / "common"), str(INV / "wyckoff"),
                str(INV.parent / "xtaldist-dev" / "inversion" / "diagnostics" / "failure_modes")]
STAGES = INV / "pipeline_results_paper_k50" / "recon_strat_n50_recovered"
S2RUN = INV / "pipeline_results_paper_k50_s2fulltest" / "recon_strat_n50_recovered"
CACHE = INV / "common" / "cache" / "test_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5"
K, KLAT, COMP_DIM = 50, 50, 30
COMP_SLICE = slice(1 + 2 * K + 1 + KLAT, 1 + 2 * K + 1 + KLAT + COMP_DIM)
SETTINGS = {"wide": (4, 3, 3200, 36), "x10": (10, 10, 8000, 120)}  # random mult, restart mult, caps
N_CHEM = 10


def fit_all(ro, sg, lat, orbit_specs, target, rmult, smult, rcap, scap, seed=42):
    """optimize_wyckoff_params (polish forced, k = 50) returning every local minimum."""
    from jax_polish import jax_polish_wyckoff
    _, bounds, n_free = ro.get_free_param_info(sg, orbit_specs)
    n_random = min(800, 40 + 30 * n_free) if n_free >= 8 else min(300, 30 + 15 * n_free)
    n_restarts = min(12, 1 + n_free // 2)
    n_random, n_restarts = min(rcap, n_random * rmult), min(scap, n_restarts * smult)
    cell = ro.lattice_params_to_cell(lat)
    tgt = target[:K]

    def ev(p):
        try:
            s = ro.build_conventional_structure(sg, lat, orbit_specs, list(p))
            cart = s.cart_coords
            if len(cart) < 2 or ro.min_interatomic_distance(cart, cell) < 0.8:
                return None
            a = ro.fast_amd_normalized(cart, cell, k=K)
            if not np.all(np.isfinite(a)):
                return None
            d = a - tgt
            return float(np.sum(d ** 2)), float(np.max(np.abs(d)))
        except Exception:
            return None

    if n_free == 0:
        r = ev([])
        return ([{"restart": -1, "fp": np.zeros(0), "mse": r[0], "linf": r[1]}] if r else []), 0
    rng = np.random.default_rng(seed)
    grid = np.array([0.0, 0.125, 0.1667, 0.25, 0.3333, 0.375, 0.5, 0.625, 0.6667, 0.75, 0.8333, 0.875])
    samples, losses, tried = [], [], 0
    while len(samples) < n_random and tried < n_random * 10:
        p = rng.choice(grid, size=n_free) if rng.random() < 0.5 else \
            np.array([rng.uniform(b[0], b[1]) for b in bounds])
        p = np.clip(p, bounds[0][0], bounds[0][1])
        r = ev(p)
        tried += 1
        if r is not None:
            samples.append(p)
            losses.append(r)
    if not samples:
        return [], n_free
    order = np.argsort([l[0] for l in losses])
    mins = [{"restart": -1, "fp": samples[order[0]], "mse": losses[order[0]][0], "linf": losses[order[0]][1]}]
    for i in range(min(n_restarts, len(samples))):
        p = jax_polish_wyckoff(sg, lat, orbit_specs, target, samples[order[i]], bounds, k=K, maxiter=250,
                               wyckoff_db=ro.WYCKOFF_DB)
        r = ev(p)
        if r is not None:
            mins.append({"restart": i, "fp": np.asarray(p), "mse": r[0], "linf": r[1]})
    return mins, n_free


def run_row(row, n, gt_dict, pipe_amd, group):
    import h5py
    import reconstruct_optimize as ro
    import eval_pipeline_pruned as ep
    from alexandria_dataset import load_element_embeddings
    from composition_recovery import CompositionRecovery
    from eval_pipeline import ELEMENT_LIST
    from pymatgen.analysis.structure_matcher import StructureMatcher, FrameworkComparator
    from pymatgen.core import Lattice, Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    from pymatgen.symmetry.groups import SpaceGroup

    gt = Structure.from_dict(gt_dict)
    sm = StructureMatcher(primitive_cell=True, scale=False, attempt_supercell=True)
    sm_fw = StructureMatcher(primitive_cell=True, scale=False, attempt_supercell=True,
                             comparator=FrameworkComparator())
    st = pickle.load(open(STAGES / f"N{n:02d}" / "state" / f"{row}.pkl", "rb"))
    with h5py.File(CACHE, "r") as f:
        r_vec = f["r_vector"][row].astype(np.float64)
        true_sg, true_n = int(f["sg"][row]), int(f["count"][row])
        true_w = np.rint(f["wyckoff_hist"][row]).astype(np.int32)
        rec_prim = f["lattice_params"][row].astype(float)
    out = {"row": int(row), "n": n, "group": group, "pipe_true_amd": pipe_amd}
    cands, _ = st["wyckoff"]
    ci = next((i for i, c in enumerate(cands) if c["n"] == true_n and c["sg"] == true_sg
               and np.array_equal(c["wyckoff_hist"], true_w)), None)
    if ci is None:
        out["error"] = "true candidate not in cached candidates"
        return out
    lat = st["lattice"].get(true_sg, (None, None))[0]
    out["reclat_used"] = False
    try:
        sga = SpacegroupAnalyzer(Structure(Lattice.from_parameters(*rec_prim), ["H"], [[0, 0, 0]]), symprec=0.01)
        if sga.get_crystal_system() == SpaceGroup.from_int_number(true_sg).crystal_system:
            lat = np.array(sga.get_conventional_standard_structure().lattice.parameters, float)
            out["reclat_used"] = True
    except Exception:
        pass
    if lat is None:
        out["error"] = "no lattice"
        return out
    geom_t, chem_t, _, _, _ = ep.extract_amd_targets(r_vec, k=K, k_lat=KLAT)
    _, element_dict = load_element_embeddings(embedding="mattervial_pca", pca_dim=15)
    _, comp_dict = load_element_embeddings(None, pca_dim=None, embedding="mattervial_nmf")
    comp = CompositionRecovery(comp_dict, ELEMENT_LIST[:89]).counts(r_vec[COMP_SLICE], int(st["nsg"][0][0]))
    tm = st["transport"][ci]["transport_matrix"]
    orbit_specs = ep.build_orbit_specs(true_sg, cands[ci]["wyckoff_hist"], tm, 89)

    for name, (rm, sm_, rc, sc) in SETTINGS.items():
        t0 = time.time()
        mins, n_free = fit_all(ro, true_sg, lat, orbit_specs, geom_t, rm, sm_, rc, sc)
        t_fit = time.time() - t0
        uniq = {}
        for m in sorted(mins, key=lambda m: m["mse"]):
            uniq.setdefault((round(m["linf"], 5), round(m["mse"], 9)), m)
        mins = list(uniq.values())
        for j, m in enumerate(mins):
            s = ro.build_conventional_structure(true_sg, lat, orbit_specs, list(m["fp"]))
            m["struct"] = s
            try:
                m["fw_match"] = bool(sm_fw.fit(gt, s))
            except Exception:
                m["fw_match"] = False
        for j, m in enumerate(mins):
            if j < N_CHEM or m["fw_match"]:
                try:
                    cs = ro.optimize_chemistry_exact(m["struct"], orbit_specs, chem_t, comp, element_dict, k=K,
                                                     transport_matrix=tm, num_elements=89,
                                                     featuriser_scoring=True)
                    m["chem_loss"] = ep._compute_amd_chem_loss(cs, chem_t, element_dict, k=K)
                    m["sm_match"] = bool(sm.fit(gt, cs))
                except Exception as exc:
                    m["chem_error"] = str(exc)[:200]
        out[name] = {"n_free": n_free, "t_fit_s": t_fit, "t_total_s": time.time() - t0,
                     "minima": [{k: (float(v) if isinstance(v, (np.floating, float)) else v)
                                 for k, v in m.items() if k not in ("fp", "struct")} | {"fp": list(map(float, m["fp"]))}
                                for m in mins]}
    return out


def main():
    import pandas as pd
    from failure_modes import category
    from pymatgen.core import Structure
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=32)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--rows", type=int, nargs="+", help="run only these rows (test)")
    ap.add_argument("--out", default="d1_fit.jsonl")
    ap.add_argument("--groups", nargs="+", default=["coords"],
                    help="failure categories to run (D1: coords; D1b: stopped select)")
    ap.add_argument("--no-control", action="store_true")
    args = ap.parse_args()
    recs = [json.loads(l) for f in sorted(S2RUN.glob("N*/records.jsonl")) for l in open(f) if l.strip()]
    coords = [r for r in recs if category(r) in args.groups]
    succ = [r for r in recs if category(r) == "success" and r.get("best_is_true_candidate")]
    ctrl = [] if args.no_control else [succ[i] for i in np.random.default_rng(0).choice(len(succ), 30, replace=False)]
    jobs = [(r, category(r)) for r in coords] + [(r, "control") for r in ctrl]
    jobs.sort(key=lambda j: -j[0]["true_n"])  # large N first: longest tasks start early
    if args.rows:
        jobs = [j for j in jobs if j[0]["row"] in args.rows]
    if args.limit:
        jobs = jobs[-args.limit:]  # smallest N for a quick test
    fp = HERE / args.out
    done = {json.loads(l)["row"] for l in open(fp)} if fp.exists() else set()
    jobs = [j for j in jobs if j[0]["row"] not in done]
    print(f"{len(coords)} {args.groups} + {len(ctrl)} control rows; {len(done)} done, {len(jobs)} to run", flush=True)
    df = pd.read_parquet(INV / "data" / "alex_mp_20" / "test.parquet",
                         columns=["positions", "cell", "atomic_numbers", "material_id"])
    df = df[df["atomic_numbers"].apply(len) >= 2].reset_index(drop=True)

    def gt_dict(r):
        x = df.iloc[r["row"]]
        assert str(x["material_id"]) == r["material_id"], r["row"]
        return Structure(np.vstack(x["cell"]).astype(float), [int(z) for z in x["atomic_numbers"]],
                         np.vstack(x["positions"]).astype(float), coords_are_cartesian=True).as_dict()

    def pipe_amd(r):
        return next((c["amd_error"] for c in r.get("recon", []) if c.get("is_true")), None)

    with ProcessPoolExecutor(args.n_jobs) as ex, open(fp, "a") as fh:
        futs = {ex.submit(run_row, r["row"], r["true_n"], gt_dict(r), pipe_amd(r), g): r["row"] for r, g in jobs}
        for fut in as_completed(futs):
            try:
                res = fut.result()
            except Exception as exc:
                res = {"row": futs[fut], "error": repr(exc)[:300]}
            fh.write(json.dumps(res) + "\n")
            fh.flush()
            print(f"row {res['row']} N={res.get('n')} {res.get('group')} done", flush=True)


if __name__ == "__main__":
    main()

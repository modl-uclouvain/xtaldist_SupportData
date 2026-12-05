"""I-n (COMPUTE_PLAN_20261121.md): why does the coordinate fit fail for the correct Wyckoff candidate?

For the stratified N=11 and N=12 test rows (label composition, baseline run
pipeline_results_paper_v20261117), the true (N, SG, Wyckoff) candidate is taken from the cached
stage outputs (state/<row>.pkl: lattice fits, candidates, transport matrices) and reconstructed
with eval_pipeline_pruned.reconstruct_candidate under three optimiser settings:
  base     as in the pipeline (coarse rejection threshold 0.3 scaled by n_free, default sampling)
  polish   gradient polish forced (no coarse rejection)
  wide     polish forced, n_random x4 (cap 3200), n_restarts x3 (cap 36)
  truelat  as base, but with the true conventional lattice of the target (SpacegroupAnalyzer,
           symprec 0.01) instead of the lattice fitted from AMD_lat: separates lattice-fit from
           coordinate-fit failures
  truelat_wide  true lattice + the "wide" optimiser settings
  reclat   lattice from R_ext only: the primitive cell recovered from AMD_lat (cache lattice_params,
           correct for 99.07 % of test rows, I-a) converted to the conventional standard cell of its
           lattice symmetry (SpacegroupAnalyzer on a one-point structure); used when its crystal
           system equals that of the candidate SG, otherwise the fitted lattice (as base)
  reclat_wide   recovered lattice + the "wide" optimiser settings
Reported per row and setting: geometric AMD error, chemistry loss, StructureMatcher match with the
target (same matcher as the pipeline), wall time.

Run (orb_env, CPU):  python diag_fit.py --n-jobs 32  ->  diag_fit.json
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
INV = HERE.parents[1]
sys.path[:0] = [str(INV), str(INV / "common"), str(INV / "wyckoff")]
RUN = INV / "pipeline_results_paper_v20261117" / "recon_strat_n50_label"
CACHE = INV / "cache" / "test_full_mattervial_pca_d40_k200_klat200_compmattervial_v20261117_cache.h5"
SETTINGS = {"base": {}, "polish": {"force_jax_polish": True},
            "wide": {"force_jax_polish": True, "n_random_mult": 4, "n_restarts_mult": 3},
            "truelat": {"true_lattice": True},
            "truelat_wide": {"true_lattice": True, "force_jax_polish": True, "n_random_mult": 4,
                             "n_restarts_mult": 3},
            "reclat": {"recovered_lattice": True},
            "reclat_wide": {"recovered_lattice": True, "force_jax_polish": True, "n_random_mult": 4,
                            "n_restarts_mult": 3}}


def run_row(row, n, setting):
    import pandas as pd
    import reconstruct_optimize as ro
    import eval_pipeline_pruned as ep
    from alexandria_dataset import load_element_embeddings
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.core import Structure
    cfg = SETTINGS[setting]
    orig = ro.optimize_wyckoff_params

    def patched(sg, lat, orbit_specs, target, k=100, n_random=None, n_restarts=None, coarse_threshold=0.3,
                force_jax_polish=False):
        if "n_random_mult" in cfg:
            free_names, bounds, n_free = ro.get_free_param_info(sg, orbit_specs)
            base_r = min(800, 40 + 30 * n_free) if n_free >= 8 else min(300, 30 + 15 * n_free)
            n_random = min(3200, base_r * cfg["n_random_mult"])
            n_restarts = min(36, (min(12, 1 + n_free // 2)) * cfg["n_restarts_mult"])
        return orig(sg, lat, orbit_specs, target, k=k, n_random=n_random, n_restarts=n_restarts,
                    coarse_threshold=coarse_threshold,
                    force_jax_polish=force_jax_polish or cfg.get("force_jax_polish", False))
    ep.optimize_wyckoff_params = patched
    st = pickle.load(open(RUN / f"N{n:02d}" / "state" / f"{row}.pkl", "rb"))
    with h5py.File(CACHE, "r") as f:
        r_vec = f["r_vector"][row].astype(np.float32)
        true_sg, true_n = int(f["sg"][row]), int(f["count"][row])
        true_w = np.rint(f["wyckoff_hist"][row]).astype(np.int32)
        comp = f["composition_histogram"][row].astype(np.float32)
        rec_prim = f["lattice_params"][row].astype(float)
    cands, _ = st["wyckoff"]
    trans = st["transport"]
    ci = next((i for i, c in enumerate(cands) if c["n"] == true_n and c["sg"] == true_sg
               and np.array_equal(c["wyckoff_hist"], true_w)), None)
    out = {"row": int(row), "n": n, "setting": setting, "true_in_candidates": ci is not None}
    if ci is None:
        return out
    lat = st["lattice"].get(true_sg, (None, None))[0]
    if lat is None:
        out["no_lattice_fit"] = True
        return out
    df = pd.read_parquet(INV / "data" / "alex_mp_20" / "test.parquet",
                         columns=["positions", "cell", "atomic_numbers"])
    df = df[df["atomic_numbers"].apply(len) >= 2].reset_index(drop=True)
    r = df.iloc[row]
    gt = Structure(np.vstack(r["cell"]).astype(float), [int(z) for z in r["atomic_numbers"]],
                   np.vstack(r["positions"]).astype(float), coords_are_cartesian=True)
    if cfg.get("true_lattice"):
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
        conv = SpacegroupAnalyzer(gt, symprec=0.01).get_conventional_standard_structure()
        lat = np.array(conv.lattice.parameters, dtype=float)
        out["true_lattice_fit_sg"] = int(SpacegroupAnalyzer(gt, symprec=0.01).get_space_group_number())
    if cfg.get("recovered_lattice"):
        from pymatgen.core import Lattice
        from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
        from pymatgen.symmetry.groups import SpaceGroup
        out["reclat_used"] = False
        if np.isfinite(rec_prim).all():
            one = Structure(Lattice.from_parameters(*rec_prim), ["H"], [[0, 0, 0]])
            sga = SpacegroupAnalyzer(one, symprec=0.01)
            if sga.get_crystal_system() == SpaceGroup.from_int_number(true_sg).crystal_system:
                lat = np.array(sga.get_conventional_standard_structure().lattice.parameters, dtype=float)
                out["reclat_used"] = True
    geom, chem, _, _, _ = ep.extract_amd_targets(r_vec, k=200, k_lat=200)
    _, element_dict = load_element_embeddings(embedding="mattervial_pca", pca_dim=15)
    t0 = time.time()
    struct, free, amd_err, chem_loss = ep.reconstruct_candidate(
        true_sg, cands[ci]["wyckoff_hist"], trans[ci]["transport_matrix"], lat, geom, 89, k=50,
        amd_chem_target=chem, element_dict=element_dict, comp_hist=comp, run_chemistry=True,
        coarse_threshold=0.3, force_jax_polish=cfg.get("force_jax_polish", False))
    out.update(seconds=time.time() - t0, amd_error=float(amd_err), chem_loss=float(chem_loss))
    try:
        out["sm_match"] = bool(StructureMatcher(primitive_cell=True, scale=False, attempt_supercell=True).fit(gt, struct)) \
            if struct is not None else False
    except Exception as exc:
        out["sm_match"], out["sm_error"] = False, str(exc)[:200]
    return out


def main():
    from joblib import Parallel, delayed
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=32)
    ap.add_argument("--settings", nargs="+", default=list(SETTINGS))
    ap.add_argument("--out", default="diag_fit.json")
    args = ap.parse_args()
    fp = HERE / args.out
    if fp.exists():
        raise FileExistsError(fp)
    jobs = []
    for n in (11, 12):
        rows = [json.loads(l)["row"] for l in open(RUN / f"N{n:02d}" / "records.jsonl")]
        jobs += [(r, n, s) for r in rows for s in args.settings]
    res = Parallel(n_jobs=args.n_jobs, batch_size=1)(delayed(run_row)(*j) for j in jobs)
    fp.write_text(json.dumps(res, indent=1))
    for n in (11, 12):
        for s in args.settings:
            R = [x for x in res if x["n"] == n and x["setting"] == s and "amd_error" in x]
            print(n, s, f"n={len(R)} SM {np.mean([x.get('sm_match', False) for x in R]):.2f} "
                  f"median AMD {np.median([x['amd_error'] for x in R]):.3f} "
                  f"median time {np.median([x['seconds'] for x in R]):.0f}s", flush=True)


if __name__ == "__main__":
    main()

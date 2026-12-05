"""M3 (midpoint pilot): inputs of the decoding strategies for the LINEAR midpoints x_lin(t) (L2 cache rows).

Rows: the 150 (pair, t) rows of M2 in the same order (m2/m2_rows.csv; 60 polymorph + 90 substitution rows), so
the labels (count, sg, wyckoff_hist, composition, assignment: those of the M2 image morph(t)) and the ground truth
(m2/m2_gt.parquet) are shared; success is judged against morph(t) by the analysis, not by the labels.
  cache_a  lattice surgery: x_lin(t) with the lattice scale and lattice block of R_ext(morph(t));
           lattice_params recovered from that block (realisable).
  cache_b  x_lin(t) unchanged; lattice_params = primitive cell of morph(t) (geodesic interpolation of the
           corresponded endpoint metric tensors; the M2 image cell; Niggli parameters).
  seeds_d  seed file for strategy d (--seed_file): for every candidate of the strategy-c state (after its rank
           stage) among the 25 best by joint score, free Wyckoff parameters from the morph images at t and
           t +- 1/8: (i) P1 candidates: the image's fractional coordinates in the decoder's cell basis (integer
           change of basis matched on the metric tensor); (ii) candidates whose SG is the image's SG at some
           symprec in SYMPRECS: refined (symmetrised) image -> wyckoff_params.structure_free_params, orbits matched
           to the candidate's Wyckoff letters. n_free asserted against build_orbit_specs. Other candidates
           (e.g. P-1 when the image has higher symmetry) get no seed (counted).
Run (orb_env, CPU): python m3_build.py caches ; python m3_build.py seeds --state m3/state_c --n-jobs 16
(state layout: <state>/state/<row>.pkl, as run_mid.sh)
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
INV = HERE.parent
sys.path[:0] = [str(HERE), str(INV), str(INV / "common"), str(INV / "coord_diffusion"), str(INV / "wyckoff")]
import common as C  # noqa: E402

OUT = HERE / "m3"
M2 = HERE / "m2"
SYMPRECS = (0.01, 0.05, 0.1, 0.2, 0.3)
TOPK = 40  # --top_k_reconstruct of strategies c and d


def stage_caches(args):
    from lattice_recovery import lattice_params_from_cell
    from pymatgen.core import Structure
    OUT.mkdir(exist_ok=True)
    meta = pd.read_csv(M2 / "m2_rows.csv")
    images = pickle.load(open(M2 / "images.pkl", "rb"))
    with h5py.File(M2 / "m2_cache.h5", "r") as f:
        base = {k: f[k][:] for k in f}
    xl = np.zeros((len(meta), base["r_vector"].shape[1]))
    vm = np.zeros_like(xl)
    with h5py.File(C.L2 / "l2_cache.h5", "r") as f:
        for i, m in meta.iterrows():
            xl[i] = f["r_vector"][C.l2_row(m.kind, int(m.pair), m.t)]
            vm[i] = pickle.load(open(HERE / "m1" / "pairs" / f"{m.kind}_{int(m.pair)}.pkl", "rb"))["vecs"][m.t]
    rows = []
    xa = xl.copy()
    xa[:, 101:152] = vm[:, 101:152]
    lat_a = np.array([C.recover(x)[0] for x in xa], np.float32)
    lat_b = []
    for i in range(len(meta)):
        lp = base["lattice_params"][i]
        if not np.isfinite(lp).all():
            s = Structure.from_dict(images[i]).get_reduced_structure("niggli")
            lp = lattice_params_from_cell(s.lattice.matrix)
        lat_b.append(lp)
    lat_b = np.array(lat_b, np.float32)
    for name, x, lat in (("a", xa, lat_a), ("b", xl, lat_b)):
        fp = OUT / f"cache_{name}.h5"
        with h5py.File(str(fp) + ".tmp", "w") as g:
            for k, v in base.items():
                g.create_dataset(k, data=v)
            g["r_vector"][...] = x.astype(g["r_vector"].dtype)
            g["lattice_params"][...] = lat
        Path(str(fp) + ".tmp").rename(fp)
        rows.append((name, int(np.isfinite(lat).all(1).sum())))
    np.save(OUT / "xlin.npy", xl)
    print("lattice recovered per cache:", rows, "of", len(meta))
    print("max |lat_a - lat_b| (same cell expected):", float(np.nanmax(np.abs(lat_a - lat_b))))


# ------------------------------------------------------------------ seeds (strategy d)
def _basis_change(G_img, G_dec):
    """Integer T (det +-1, entries -2..2) minimising ||T G_img T^T - G_dec|| / ||G_dec||."""
    best = None
    for det in (1, -1):
        Ts = C.int_mats((-2, -1, 0, 1, 2), det).astype(float)
        R = np.einsum("nij,jk,nlk->nil", Ts, G_img, Ts)
        e = np.linalg.norm(R - G_dec, axis=(1, 2)) / np.linalg.norm(G_dec)
        i = int(e.argmin())
        if best is None or e[i] < best[1]:
            best = (Ts[i], float(e[i]))
    return best


def _seed_row(task):
    import warnings
    warnings.filterwarnings("ignore")
    import eval_pipeline_pruned as ep
    import wyckoff_params as WP
    from pymatgen.core import Lattice, Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    import reconstruct_optimize as ro
    from reconstruct_optimize import lattice_params_to_cell
    row, st_fp, pair_fp, t, lat_rec = task
    st = pickle.load(open(st_fp, "rb"))
    pair = pickle.load(open(pair_fp, "rb"))
    cands, _ = st["wyckoff"]
    js = ep.compute_calibrated_joint_scores(cands, st["transport"], {**st["nsg"][2], "top_n": st["nsg"][0],
                                                                     "top_sg": st["nsg"][1]})
    order = np.argsort(js)[::-1][:TOPK]
    imgs = [Structure.from_dict(pair["images"][s]) for s in (t - 0.125, t, t + 0.125)]
    # decoder cell per SG: recovered conventional cell (crystal system match) else the lattice state params
    one = Structure(Lattice.from_parameters(*lat_rec), ["H"], [[0, 0, 0]])
    sga1 = SpacegroupAnalyzer(one, symprec=0.01)
    rec_sys, rec_params = sga1.get_crystal_system(), np.array(sga1.get_conventional_standard_structure().lattice.parameters)
    from pymatgen.symmetry.groups import SpaceGroup
    seeds, log = {}, []
    for ci in order:
        cd = cands[ci]
        sg, w = int(cd["sg"]), np.rint(cd["wyckoff_hist"]).astype(np.int16)
        specs = ep.build_orbit_specs(sg, cd["wyckoff_hist"], st["transport"][ci]["transport_matrix"], 89)
        n_free = sum(len(ro.get_wyckoff_free_params(sg, o["letter"])) for o in specs)
        params = rec_params if SpaceGroup.from_int_number(sg).crystal_system == rec_sys else \
            (st["lattice"].get(sg, (None, None))[0])
        got = []
        for im in imgs:
            try:
                if sg == 1:
                    if params is None:
                        continue
                    cell = lattice_params_to_cell(np.asarray(params, float))
                    p = im.get_reduced_structure("niggli")
                    T, err = _basis_change(p.lattice.matrix @ p.lattice.matrix.T, cell @ cell.T)
                    if err > 0.15 or len(p) != len(specs):
                        continue
                    f = (p.frac_coords @ np.linalg.inv(T)) % 1.0
                    got.append(f.reshape(-1))
                    continue
                for tol in SYMPRECS:
                    sga = SpacegroupAnalyzer(im, symprec=tol)
                    if sga.get_space_group_number() != sg:
                        continue
                    _, orbits = WP.structure_free_params(sga.get_refined_structure(), sg)
                    fp = WP.params_for_orbit_specs(orbits, specs)
                    if len(fp) == n_free:
                        got.append(fp)
                        break
            except Exception as e:  # noqa: BLE001
                log.append(f"{sg}:{type(e).__name__}")
        if got:
            arr = np.array(got, float)
            assert arr.shape[1] == n_free, (row, sg, arr.shape, n_free)
            seeds[(row, sg, w.tobytes())] = arr
        log.append((sg, int(cd["n"]), len(got)))
    return row, seeds, log


def stage_seeds(args):
    import pandas as pd
    meta = pd.read_csv(M2 / "m2_rows.csv")
    with h5py.File(OUT / "cache_b.h5", "r") as f:
        lat = f["lattice_params"][:].astype(float)
    tasks = []
    for fp in sorted((Path(args.state) / "state").glob("*.pkl")):
        row = int(fp.stem)
        m = meta.iloc[row]
        if args.kind and m.kind != args.kind:
            continue
        tasks.append((row, str(fp), str(HERE / "m1" / "pairs" / f"{m.kind}_{int(m.pair)}.pkl"), float(m.t), lat[row]))
    if args.limit:
        tasks = tasks[:args.limit]
    from multiprocessing import Pool
    seeds, stats = {}, []
    with Pool(args.n_jobs) as pool:
        for row, s, log in pool.imap_unordered(_seed_row, tasks):
            seeds.update(s)
            n_c = sum(1 for x in log if isinstance(x, tuple))
            n_s = sum(1 for x in log if isinstance(x, tuple) and x[2] > 0)
            p1 = [x for x in log if isinstance(x, tuple) and x[0] == 1]
            stats.append(dict(row=row, cands=n_c, seeded=n_s, p1_seeded=sum(x[2] > 0 for x in p1),
                              errors=";".join(x for x in log if isinstance(x, str))[:200]))
    out = Path(args.out)
    pickle.dump(seeds, open(str(out) + ".tmp", "wb"))
    Path(str(out) + ".tmp").rename(out)
    st = pd.DataFrame(stats).sort_values("row")
    st.to_csv(out.with_suffix(".csv"), index=False)
    print(f"{len(seeds)} seeded candidates over {len(st)} rows; rows with >= 1 seed: {(st.seeded > 0).sum()}; "
          f"P1 candidates seeded: {st.p1_seeded.sum()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["caches", "seeds"])
    ap.add_argument("--state", default=str(OUT / "state_c"))
    ap.add_argument("--out", default=str(OUT / "seeds_d.pkl"))
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--kind", default=None)
    args = ap.parse_args()
    {"caches": stage_caches, "seeds": stage_seeds}[args.stage](args)


if __name__ == "__main__":
    main()

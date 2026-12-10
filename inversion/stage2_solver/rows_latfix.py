"""2026-12-09: u252 inputs with the lattice-recovery rerun (latfix_20261207/heldout) on the changed rows.
Copies rows/u252_inputs.pkl and, for the changed u252 rows only, replaces the recovered cell (cache rec_prim), the
decoder cell (adapters.final_decoder_cell; fallback: the rerun state's per-space-group fit, else recomputed, as
adapters.decoder_cell) and the transport (heldout/oracle/transport_true_latfix.pkl). Every other row is unchanged.
Output: rows/u252_inputs_latfix.pkl. Run (orb_env, CPU, from stage2_solver): python rows_latfix.py
"""
import glob
import json
import pickle

import h5py
import numpy as np

import adapters as A

L = A.RUN / "latfix_20261207" / "heldout"
inp = pickle.load(open(A.OUT / "rows" / "u252_inputs.pkl", "rb"))
tr = pickle.load(open(A.RUN / "heldout" / "oracle" / "transport_true_latfix.pkl", "rb"))
changed = [r for r in json.load(open(L / "rows" / "rerun_rows.json"))["changed"] if r in inp]
with h5py.File(L / "cache_latfix.h5", "r") as f:
    for r in changed:
        v = inp[r]
        rec = f["lattice_params"][r].astype(float)
        cr = dict(v["cache"], rec_prim=rec)
        lat, src = A.final_decoder_cell(rec, cr["sg"])
        err = None
        if lat is None:
            import eval_pipeline_pruned as ep
            import reconstruct_optimize as ro
            (sp,) = glob.glob(f"{L}/state/*/state/{r}.pkl")
            st = pickle.load(open(sp, "rb"))
            if cr["sg"] in st["lattice"]:
                lp, err = st["lattice"][cr["sg"]]; src = "fit_cached"
            else:
                _, _, lat_t, pv = A.rext_targets(cr["r_vec"])
                lp, err = ep.compute_lattice_amd_error(cr["sg"], pv * ro.get_centering_factor(cr["sg"]), lat_t, k_lat=A.KLAT)
                src = "fit"
            lat = None if lp is None else np.asarray(lp, float)
            err = None if err is None else float(err)
        old = v["cells"]["dec"]
        v["cache"] = cr
        v["cells"] = dict(v["cells"], dec=(lat, src, err))
        t = tr[r]
        assert t["sg"] == cr["sg"] and np.array_equal(np.rint(t["wyckoff_hist"]), cr["w"])
        v["transport"] = {"tm": t["transport_matrix"], "comp": t["comp"]}
        print(r, "dec cell", old[1], np.round(old[0], 3) if old[0] is not None else None, "->", src, np.round(lat, 3) if lat is not None else None)
pickle.dump(inp, open(A.OUT / "rows" / "u252_inputs_latfix.pkl", "wb"))
print("changed u252 rows:", changed)

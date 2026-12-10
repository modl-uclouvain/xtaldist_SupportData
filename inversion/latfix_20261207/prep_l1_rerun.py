"""Prepare the lattice-recovery rerun of the noise test (L1): for each noise level, the rows whose cell changes with the
revised recover_lattice (census_l1_l3.py) plus 10 control rows with an unchanged lattice (seed 0). Writes
latfix_20261207/l1/test_l1_sigma<s>_k50_cache.h5 (copy of the noisy cache with lattice_params replaced on the changed
rows; checked) and latfix_20261207/l1/sigma<s>/test_l1_N<NN>.npy (row lists per N, possibly empty) and rerun_rows.json.
Usage (from xtaldist_inv): python latfix_20261207/prep_l1_rerun.py
"""
import glob, json, shutil
from pathlib import Path
import h5py, numpy as np, pandas as pd
OUT = Path("latfix_20261207/l1")
byN = {int(Path(p).stem[-2:]): set(np.load(p).tolist()) for p in glob.glob("eval_sets/l1/test_l1_N*.npy")}
for s in ("0.0", "0.01", "0.03", "0.1"):
    cen = pd.read_csv(f"latfix_20261207/census/l1_sigma{s}.csv").set_index("row")
    changed = sorted(int(r) for r in cen.index[cen.category.isin(["nan_to_cell", "changed", "cell_to_nan"])])
    control = sorted(int(r) for r in np.random.default_rng(0).choice(cen.index[cen.category == "same"], 10, replace=False))
    src, dst = Path(f"common/cache/l1/test_l1_sigma{s}_k50_cache.h5"), OUT / f"test_l1_sigma{s}_k50_cache.h5"
    OUT.mkdir(parents=True, exist_ok=True); shutil.copyfile(src, dst)
    newp = cen[[f"new_{k}" for k in ("a", "b", "c", "alpha", "beta", "gamma")]]
    with h5py.File(dst, "r+") as f:
        for r in changed:
            f["lattice_params"][r] = newp.loc[r].to_numpy(np.float32)
    with h5py.File(src, "r") as a, h5py.File(dst, "r") as b:
        x, y = a["lattice_params"][:], b["lattice_params"][:]
        diff = set(np.where(~((x == y) | (np.isnan(x) & np.isnan(y))).all(1))[0].tolist())
        assert diff <= set(changed), s
    d = OUT / f"sigma{s}"; d.mkdir(exist_ok=True)
    sel = set(changed) | set(control)
    for n, rows in byN.items():
        np.save(d / f"test_l1_N{n:02d}.npy", np.array(sorted(rows & sel), np.int64))
    json.dump({"changed": changed, "control": control, "census": cen.category.value_counts().to_dict()},
              open(d / "rerun_rows.json", "w"), indent=1)
    print(f"sigma {s}: {len(changed)} changed + {len(control)} control rows")

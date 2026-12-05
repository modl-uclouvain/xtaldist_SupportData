"""I4.2: fixed inversion evaluation sets on the Alex-MP-20 test split (k=200 cache rows).
S_strat: 50 rows per N = 2..20 (all rows where fewer exist), seed 0.
S_rand: 1000 uniformly random rows, seed 1."""
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "cache" / "test_full_mattervial_pca_d40_k200_klat200_compmattervial_cache.h5"
OUT = ROOT / "eval_sets"

with h5py.File(CACHE, "r") as f:
    count, sg = f["count"][:], f["sg"][:]
df = pd.read_parquet(ROOT / "data" / "alex_mp_20" / "test.parquet", columns=["atomic_numbers", "material_id"])
df = df[df["atomic_numbers"].apply(len) >= 2].reset_index(drop=True)
assert len(df) == len(count) and (df["atomic_numbers"].apply(len).to_numpy() == count).all()

rng = np.random.default_rng(0)
strat = []
for n in range(2, 21):
    rows = np.where(count == n)[0]
    strat.append(np.sort(rng.choice(rows, min(50, len(rows)), replace=False)))
    print(f"N={n:2d}: {len(rows):5d} rows, taken {len(strat[-1])}")
strat = np.concatenate(strat)
rand = np.sort(np.random.default_rng(1).choice(len(count), 1000, replace=False))

OUT.mkdir(exist_ok=True)
for name, idx in (("test_strat_n50_seed0", strat), ("test_rand1000_seed1", rand)):
    np.save(OUT / f"{name}.npy", idx)
    pd.DataFrame({"row": idx, "material_id": df["material_id"].to_numpy()[idx],
                  "N": count[idx], "sg": sg[idx]}).to_csv(OUT / f"{name}.csv", index=False)
    print(name, len(idx))

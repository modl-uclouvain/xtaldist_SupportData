"""MP-20 CSV splits (data/mp20/{train,val,test}.csv, CDVAE/DiffCSP split) -> parquet in the Alex-MP-20 layout.

The structure of each row is the `cif` column parsed by Structure.from_str(cif, fmt="cif"), exactly as
benchmarks/novelty_distance/ndutils/structures.load_mp20 (used for MP-20 novelty in latent/g1_generators.py) reads
it; no primitive reduction or symmetrisation. Columns positions (Cartesian, A), cell (rows = lattice vectors, A),
atomic_numbers, material_id, in CSV row order, so that rebuild_cache.py / AlexandriaDataset featurise MP-20 with the
same code path as Alex-MP-20 (v6 MP-20 stream, reports/v6/STATUS_mp20.md).
Run from xtaldist_inv (orb_env): python scripts/mp20_to_parquet.py [--limit L]
  -> data/mp20/mp20_{train,val,test}.parquet (never overwritten; delete by hand to rebuild)
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

INV = Path(__file__).resolve().parent.parent
SRC = INV.parent / "data" / "mp20"
DST = INV / "data" / "mp20"


def main():
    from pymatgen.core import Structure
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="tests: first L rows, written with suffix _limit<L>")
    a = ap.parse_args()
    DST.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "test"):
        out = DST / (f"mp20_{split}" + (f"_limit{a.limit}" if a.limit else "") + ".parquet")
        if out.exists():
            print(f"{out} exists, skipped")
            continue
        df = pd.read_csv(SRC / f"{split}.csv", index_col=0)
        if a.limit:
            df = df.iloc[:a.limit]
        rows = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for mid, cif in zip(df["material_id"], df["cif"]):
                s = Structure.from_str(cif, fmt="cif")
                rows.append({"positions": [list(map(float, p)) for p in s.cart_coords],
                             "cell": [list(map(float, v)) for v in s.lattice.matrix],
                             "atomic_numbers": [int(z) for z in s.atomic_numbers], "material_id": mid})
        o = pd.DataFrame(rows)
        n = o["atomic_numbers"].apply(len)
        o.to_parquet(out)
        print(f"{split}: {len(o)} rows ({int((n < 2).sum())} with one site), "
              f"sites {n.min()}..{n.max()}, unique ids {o['material_id'].nunique()} -> {out}")


if __name__ == "__main__":
    main()

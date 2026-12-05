"""L2 (COMPUTE_PLAN_20261121.md, decoded interpolation): pairs, interpolated R_ext, cache and nominal ground truth.

Pairs (test split, k = 50 cache labels, N <= 12):
  (i)  substitution: same space group, Wyckoff histogram and N; compositions equal except one element replaced by
       an element of the same periodic-table group with the same count (isovalent). At most 3 pairs per space
       group, N_SUB pairs, seed 0.
  (ii) polymorph: same composition and N, different space group; one pair per composition, N_POLY pairs, seed 0.
Interpolation: x(t) = (1 - t) x_A + t x_B, t in TS (the endpoints are decoded as controls). Linear interpolation
is the same in raw and in standardised R_ext (standardisation is affine per dimension). The cell is recovered
from the interpolated lattice block without the exactness gate (as in L1).

Outputs (latent/l2/): l2_cache.h5 (rows = pair x t; labels of A), l2_gt.parquet (nominal ground truth: A for
t < 0.5, B otherwise; only the endpoints have a meaningful match), l2_rows.csv (row -> kind, pair, t, A, B,
material ids, compositions), indices l2_idx.npy. Run (orb_env, CPU): python l2_make_cache.py --n-jobs 32
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
INV = HERE.parent
sys.path[:0] = [str(HERE)]
from l1_make_noisy_cache import CACHE, recover  # noqa: E402

OUT = HERE / "l2"
TS = (0.0, 0.25, 0.5, 0.75, 1.0)
N_SUB, N_POLY, NMAX = 30, 20, 12
KEYS = ("count", "sg", "wyckoff_hist", "composition_histogram", "assignment_matrix", "r_vector", "lattice_params")


def comp_key(zs):
    return tuple(sorted(Counter(zs).items()))


def main():
    from pymatgen.core import Element
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=32)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    df = pd.read_parquet(INV / "data" / "alex_mp_20" / "test.parquet",
                         columns=["positions", "cell", "atomic_numbers", "material_id"])
    df = df[df["atomic_numbers"].apply(len) >= 2].reset_index(drop=True)
    with h5py.File(CACHE, "r") as f:
        sg, cnt = f["sg"][:], f["count"][:]
        wh = np.rint(f["wyckoff_hist"][:]).astype(np.int16)
        lat_ok = np.isfinite(f["lattice_params"][:]).all(1)
    assert len(df) == len(sg)
    comps = [comp_key(z) for z in df["atomic_numbers"]]
    ok = np.where((cnt <= NMAX) & lat_ok)[0]
    rng = np.random.default_rng(0)

    # (i) substitution pairs
    groups = {}
    for i in ok:
        groups.setdefault((int(sg[i]), wh[i].tobytes(), int(cnt[i])), []).append(i)
    sub, per_sg = [], Counter()
    keys = list(groups)
    rng.shuffle(keys)
    for key in keys:
        members = groups[key]
        found = None
        for a_i, a in enumerate(members):
            for b in members[a_i + 1:]:
                ca, cb = dict(comps[a]), dict(comps[b])
                if len(ca) != len(cb):
                    continue
                diff_a = [z for z in ca if z not in cb]
                diff_b = [z for z in cb if z not in ca]
                if len(diff_a) != 1 or len(diff_b) != 1 or ca[diff_a[0]] != cb[diff_b[0]]:
                    continue
                if any(ca[z] != cb[z] for z in ca if z in cb):
                    continue
                ea, eb = Element.from_Z(diff_a[0]), Element.from_Z(diff_b[0])
                if ea.group == eb.group:
                    found = (a, b, f"{ea.symbol}->{eb.symbol}")
                    break
            if found:
                break
        if found and per_sg[key[0]] < 3:
            sub.append(found)
            per_sg[key[0]] += 1
        if len(sub) >= N_SUB:
            break

    # (ii) polymorph pairs
    by_comp = {}
    for i in ok:
        by_comp.setdefault(comps[i], []).append(i)
    poly = []
    cks = [c for c, m in by_comp.items() if len({int(sg[i]) for i in m}) > 1]
    rng.shuffle(cks)
    for c in cks:
        m = by_comp[c]
        a = m[0]
        b = next((j for j in m[1:] if sg[j] != sg[a] and cnt[j] == cnt[a]), None)
        if b is not None:
            poly.append((a, b, "polymorph"))
        if len(poly) >= N_POLY:
            break
    print(f"substitution pairs {len(sub)}, polymorph pairs {len(poly)}", flush=True)

    rows, src = [], []
    for kind, pairs in (("substitution", sub), ("polymorph", poly)):
        for p, (a, b, lab) in enumerate(pairs):
            for t in TS:
                rows.append(dict(kind=kind, pair=p, t=t, A=int(a), B=int(b), label=lab,
                                 mid_A=df.at[a, "material_id"], mid_B=df.at[b, "material_id"],
                                 N=int(cnt[a]), sg_A=int(sg[a]), sg_B=int(sg[b])))
    meta = pd.DataFrame(rows)
    with h5py.File(CACHE, "r") as f:
        A = meta["A"].to_numpy()
        B = meta["B"].to_numpy()
        t = meta["t"].to_numpy()[:, None]
        x = (1 - t) * f["r_vector"][sorted(set(A))][np.searchsorted(sorted(set(A)), A)].astype(np.float64) + \
            t * f["r_vector"][sorted(set(B))][np.searchsorted(sorted(set(B)), B)].astype(np.float64)
        with ProcessPoolExecutor(args.n_jobs) as ex:
            lat = list(ex.map(recover, x, chunksize=2))
        with h5py.File(OUT / "l2_cache.h5", "w") as g:
            for k in KEYS:
                src_rows = np.where(t[:, 0] < 0.5, A, B)
                d = f[k][sorted(set(src_rows))][np.searchsorted(sorted(set(src_rows)), src_rows)]
                g.create_dataset(k, data=d)
            g["r_vector"][...] = x.astype(g["r_vector"].dtype)
            g["lattice_params"][...] = np.array([l[0] for l in lat], np.float32)
    meta["lat_residual"] = [l[1] for l in lat]
    gt_rows = np.where(meta["t"] < 0.5, meta["A"], meta["B"])
    df.iloc[gt_rows].reset_index(drop=True).to_parquet(OUT / "l2_gt.parquet")
    meta.to_csv(OUT / "l2_rows.csv", index_label="row")
    np.save(OUT / "l2_idx.npy", np.arange(len(meta)))
    print(meta.groupby(["kind", "t"])["lat_residual"].median().round(4).to_string(), flush=True)
    print(meta.drop_duplicates(["kind", "pair"])[["kind", "label", "N", "sg_A", "sg_B"]]
          .to_string(), flush=True)


if __name__ == "__main__":
    main()

"""L3 (COMPUTE_PLAN_20261121.md): decoding of new vectors sampled in R_ext.

Groups: (N, space group) groups of the Alex-MP-20 training split with N <= 12 and >= MIN_GROUP members with a
recovered lattice, in standardised R_ext (global training mean and standard deviation). For each N = 2..12,
S_PER_N vectors; the group is drawn with probability proportional to its size (seed 0). Two samplers:
  gauss  Gaussian in the group's 10 leading principal directions (rank Q = min(10, n - 1), eigenvalues reduced by
         the mean residual eigenvalue as in probabilistic PCA; the isotropic residual term is not sampled, since in a
         pilot it moved the lattice block away from any cell): x = mu + W z
  local  x = (1 - l) x_a + l x_b for a random member a, b one of its K_LOCAL nearest members (excluding exact
         duplicates), l ~ U(0.25, 0.75)
Outputs go to latent/l3/<sampler>/. The cell is recovered from the sampled lattice block without the exactness gate (as in L1).
The sampled vectors are new points of R_ext; they are in general not the representation of any crystal.

Nominal labels (needed by the pipeline's diagnostics; no ground truth exists) are those of the nearest training
member of the group (standardised L2), whose structure is also written as the nominal ground truth. Recorded per
sample: d_nn (standardised L2 distance to that member) and, for scale, the group's median leave-one-out
nearest-neighbour distance between training members (d_nn_train, on up to 200 members).

Outputs (latent/l3/): l3_cache.h5, l3_gt.parquet, l3_rows.csv, l3_N{NN}.npy (cache rows per N).
Run (orb_env, CPU): python latent/l3_make_cache.py --n-jobs 32 [--s-per-n 50]
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
INV = HERE.parent
sys.path[:0] = [str(HERE)]
from l1_make_noisy_cache import recover  # noqa: E402

TRAIN = INV / "common" / "cache" / "train_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5"
OUT = HERE / "l3"
KEYS = ("count", "sg", "wyckoff_hist", "composition_histogram", "assignment_matrix", "r_vector", "lattice_params")
MIN_GROUP, Q, NMAX = 50, 10, 12
K_LOCAL, LAM_LOCAL = 5, (0.25, 0.75)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=32)
    ap.add_argument("--s-per-n", type=int, default=30)
    ap.add_argument("--sampler", choices=["gauss", "local"], required=True)
    ap.add_argument("--out-name", default=None, help="output folder under l3/ (default: the sampler name)")
    args = ap.parse_args()
    out = OUT / (args.out_name or args.sampler)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    with h5py.File(TRAIN, "r") as f:
        cnt, sg = f["count"][:], f["sg"][:]
        ok = np.isfinite(f["lattice_params"][:]).all(1) & (cnt <= NMAX)
        X = f["r_vector"][:].astype(np.float64)
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    groups = {}
    for i in np.flatnonzero(ok):
        groups.setdefault((int(cnt[i]), int(sg[i])), []).append(i)
    groups = {k: np.array(v) for k, v in groups.items() if len(v) >= MIN_GROUP}
    rows, xs = [], []
    for N in range(2, NMAX + 1):
        keys = [k for k in groups if k[0] == N]
        size = np.array([len(groups[k]) for k in keys], float)
        pick = rng.choice(len(keys), args.s_per_n, p=size / size.sum())
        for gi in np.unique(pick):
            k = keys[gi]
            m = groups[k]
            Z = (X[m] - mu) / sd
            gm = Z.mean(0)
            C = Z - gm
            _, s, vt = np.linalg.svd(C, full_matrices=False)
            lam = s ** 2 / (len(m) - 1)
            q = min(Q, len(m) - 1)
            sig2 = lam[q:].sum() / (Z.shape[1] - q)
            W = vt[:q].T * np.sqrt(np.maximum(lam[:q] - sig2, 0))
            sub = m if len(m) <= 200 else rng.choice(m, 200, replace=False)
            Zs = (X[sub] - mu) / sd
            dmin = []
            for zr in Zs:  # leave-one-out nearest neighbour (exact duplicates also excluded)
                dd = np.sqrt(((Z - zr) ** 2).sum(1))
                dmin.append(dd[dd > 0].min())
            d_train = float(np.median(dmin))
            for _ in range(int((pick == gi).sum())):
                extra = {}
                if args.sampler == "gauss":
                    z = gm + W @ rng.standard_normal(q)
                else:
                    a = int(rng.integers(len(m)))
                    da = np.sqrt(((Z - Z[a]) ** 2).sum(1))
                    da[da == 0] = np.inf  # the member itself and exact duplicates
                    b = int(rng.choice(np.argsort(da)[:K_LOCAL]))
                    lam_ = float(rng.uniform(*LAM_LOCAL))
                    z = (1 - lam_) * Z[a] + lam_ * Z[b]
                    extra = dict(src_a=int(m[a]), src_b=int(m[b]), lam=lam_)
                dn = np.sqrt(((Z - z) ** 2).sum(1))
                j = int(m[dn.argmin()])
                xs.append(mu + sd * z)
                rows.append(dict(N=N, sg=k[1], group_size=len(m), nearest_train=j, d_nn=float(dn.min()),
                                 d_nn_train=d_train, **extra))
    x = np.array(xs)
    meta = pd.DataFrame(rows)
    with ProcessPoolExecutor(args.n_jobs) as ex:
        lat = list(ex.map(recover, x, chunksize=4))
    src = meta["nearest_train"].to_numpy()
    with h5py.File(TRAIN, "r") as f, h5py.File(out / "l3_cache.h5", "w") as g:
        for k in KEYS:
            u, inv = np.unique(src, return_inverse=True)
            g.create_dataset(k, data=f[k][u][inv])
        g["r_vector"][...] = x.astype(g["r_vector"].dtype)
        g["lattice_params"][...] = np.array([l[0] for l in lat], np.float32)
    meta["lat_residual"] = [l[1] for l in lat]
    df = pd.read_parquet(INV / "data" / "alex_mp_20" / "train.parquet",
                         columns=["positions", "cell", "atomic_numbers", "material_id"])
    df = df[df["atomic_numbers"].apply(len) >= 2].reset_index(drop=True)
    df.iloc[src].reset_index(drop=True).to_parquet(out / "l3_gt.parquet")
    meta["material_id_nearest"] = df["material_id"].to_numpy()[src]
    meta.to_csv(out / "l3_rows.csv", index_label="row")
    for N in range(2, NMAX + 1):
        np.save(out / f"l3_N{N:02d}.npy", meta.index[meta["N"] == N].to_numpy())
    print(f"{len(meta)} samples from {meta.groupby(['N', 'sg']).ngroups} groups; no lattice "
          f"{int(np.isnan(meta['lat_residual']).sum())}", flush=True)
    print(meta.groupby("N")[["d_nn", "d_nn_train", "lat_residual"]].median().round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()

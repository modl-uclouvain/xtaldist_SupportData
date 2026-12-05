"""I6.2: recompute R_ext with the current xtaldist code for random cache rows
and compare block by block with the cached r_vector. Read-only on the cache."""
import argparse
import json
import multiprocessing as mp
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "common"))
sys.path.insert(0, str(ROOT))
import alexandria_dataset as ad  # noqa: E402


def blocks(k, k_lat, total):
    b = {"lc_geo": (0, 1), "geo_shape": (1, 1 + k), "amd_chem": (1 + k, 1 + 2 * k),
         "lc_lat": (1 + 2 * k, 2 + 2 * k), "lat_shape": (2 + 2 * k, 2 + 2 * k + k_lat)}
    b["composition"] = (2 + 2 * k + k_lat, total)
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=ROOT / "manneback_check" / "i6_2_cache_consistency.json")
    ap.add_argument("--k", type=int, default=200)
    ap.add_argument("--emb-comp", default="mattervial", help="composition embedding (mattervial, mattervial_nmf)")
    ap.add_argument("--cache", type=Path, default=None, help="cache file (default: the July k=200 cache)")
    a = ap.parse_args()

    k = k_lat = a.k
    chem_dim = pca_dim = 40
    emb, emb_comp = "mattervial_pca", a.emb_comp
    cache = a.cache or ROOT / "cache" / f"{a.split}_full_{emb}_d{chem_dim}_k{k}_klat{k_lat}_comp{emb_comp}_cache.h5"

    df = pd.read_parquet(ROOT / "data" / "alex_mp_20" / f"{a.split}.parquet",
                         columns=["positions", "cell", "atomic_numbers", "material_id"])
    df = df[df["atomic_numbers"].apply(len) >= 2].reset_index(drop=True)
    with h5py.File(cache, "r") as f:
        n_rows = f["r_vector"].shape[0]
        assert n_rows == len(df), f"cache rows {n_rows} != filtered parquet rows {len(df)}"
        idx = np.sort(np.random.default_rng(a.seed).choice(n_rows, a.n, replace=False))
        cached = f["r_vector"][idx].astype(np.float64)
        cached_count = f["count"][idx]

    _, element_dict = ad.load_element_embeddings(h5_path=None, pca_dim=pca_dim, embedding=emb)
    _, comp_dict = ad.load_element_embeddings(None, pca_dim=None, embedding=emb_comp)
    tasks = [(int(i), df.iloc[i]["cell"], df.iloc[i]["positions"], df.iloc[i]["atomic_numbers"]) for i in idx]
    init = (element_dict, k, k_lat, chem_dim, pca_dim, emb, emb_comp, None, {}, comp_dict)
    with mp.Pool(a.n_workers, initializer=ad._worker_init, initargs=init) as pool:
        res = dict((r[0], r) for r in pool.map(ad._compute_features_worker, tasks))

    fresh, ok = [], []
    for j, i in enumerate(idx):
        r = res[int(i)]
        if r[1] is None:
            print("failed", i, r[2]); continue
        fresh.append(r[1].astype(np.float64)); ok.append(j)
    fresh = np.array(fresh); cached = cached[ok]
    extra = fresh.shape[1] - cached.shape[1]
    print(f"fresh dim {fresh.shape[1]}, cached dim {cached.shape[1]}; trailing dims absent from cache: {extra}")
    fresh = fresh[:, :cached.shape[1]]

    out = {"cache": str(cache), "n_compared": len(ok), "seed": a.seed,
           "fresh_dim": int(cached.shape[1] + extra), "cached_dim": int(cached.shape[1]),
           "trailing_dims_absent_from_cache": int(extra), "blocks": {}}
    for name, (s, e) in blocks(k, k_lat, cached.shape[1]).items():
        d = np.abs(fresh[:, s:e] - cached[:, s:e]).max(1)
        rel = d / (np.abs(cached[:, s:e]).max(1) + 1e-12)
        out["blocks"][name] = {"range": [s, e], "max_abs": float(d.max()),
                               "median_abs": float(np.median(d)), "max_rel": float(rel.max()),
                               "n_rows_abs_gt_1e-4": int((d > 1e-4).sum())}
        print(f"{name:12s} [{s:4d}:{e:4d}] max_abs={d.max():.3e} median={np.median(d):.3e} "
              f"max_rel={rel.max():.3e} rows>1e-4: {(d > 1e-4).sum()}/{len(d)}")
    worst = np.abs(fresh - cached).max(1)
    out["worst_rows"] = [{"row": int(idx[ok[j]]), "material_id": str(df.iloc[idx[ok[j]]]["material_id"]),
                          "max_abs": float(worst[j])} for j in np.argsort(-worst)[:10]]
    a.out.parent.mkdir(exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()

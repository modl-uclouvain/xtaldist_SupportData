"""N4 (B4) — FPS stratification vs learned descriptors.

Coreset quality comparison between f_R (z-scored + exact-R order via
greedy max-min on the segwise metric approximated by the euclidean
embedding) and learned features (cftd-GNN, MACE — the ecumetric's
practical proxy when SPACE weights are unavailable).

Metrics per descriptor:
  coverage radius curve   r(k) = new-point distance to selected set
  label-diversity         unique space groups + chemical systems in the
                          coreset vs a random baseline
  property nMAE           kNN regression (e_above_hull, dft_band_gap)
                          trained on the FPS coreset, tested on the rest
  GFRE                    ridge reconstruction of each descriptor from
                          each other descriptor (information coupling)

Usage (xtaldist_env):
  python b4_fps_stratification.py --dataset alex_mp20 \
      --learned-features data/features/b4_learned.parquet
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from ndutils.fps import fps_order  # noqa: E402
from ndutils.paths import DATA_DIR, FIG_DIR, STATIC_EMB_H5  # noqa: E402
from ndutils.rfeatures import (  # noqa: E402
    N_GAUSS, append_gauss, load_static_embeddings, reucl_z)
from ndutils.stats import gfre, knn_nmae  # noqa: E402
from ndutils.structures import load_alex_mp20, load_mp20  # noqa: E402
from b1_tnovd_r import featurize  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("b4")

# The paper's N4 figure/text compare f_R against all four of these.
REQUIRED_LEARNED = ("cftd_gnn", "mace_proj128", "mace_pooled", "ecumetric")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="alex_mp20",
                    choices=["alex_mp20", "mp20"])
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=8000)
    ap.add_argument("--k-amd", type=int, default=50)
    ap.add_argument("--w-chem", type=float, default=0.5)
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--learned-features", type=Path,
                    default=DATA_DIR / "features" / "b4_learned_v2.parquet",
                    help="learned featurisers; REQUIRED unless --no-learned")
    ap.add_argument("--no-learned", action="store_true",
                    help="explicitly run f_R only (for debugging)")
    ap.add_argument("--allow-reduced", action="store_true",
                    help="allow overwriting outputs that contain more "
                         "descriptors than this run produces")
    ap.add_argument("--scale", choices=["a0", "lc"], default="a0")
    args = ap.parse_args()
    sfx = "" if args.scale == "a0" else "_lc"

    rng = np.random.default_rng(args.seed)
    emb = load_static_embeddings(STATIC_EMB_H5)
    load = load_alex_mp20 if args.dataset == "alex_mp20" else load_mp20
    structs, labels = load(args.split, n=args.n, seed=args.seed)

    logger.info("Featurizing %d structures (f_R) ...", len(structs))
    n4_dir = DATA_DIR / f"n4_cache{sfx}"
    n4_dir.mkdir(exist_ok=True)
    F_r, ok = featurize(structs, emb, args.k_amd, args.w_chem, args.n_jobs,
                        scale=args.scale,
                        cache=n4_dir / f"{args.dataset}_{args.split}_{len(structs)}.npz")
    F_r, ok = append_gauss(
        F_r, ok, f"{args.dataset}_{args.split}_{len(structs)}")
    structs = [s for s, o in zip(structs, ok) if o]
    labels = labels[ok].reset_index(drop=True)
    F_r = F_r[ok]
    F_raw = F_r.copy()
    mu, sd = F_r[:, :-N_GAUSS].mean(0), F_r[:, :-N_GAUSS].std(0) + 1e-12
    F_r = reucl_z(F_r, mu, sd)

    # dump aligned pkl for the learned-featurization job
    import pickle
    pkl_path = DATA_DIR / "n4_cache" / f"{args.dataset}_{args.split}_{len(structs)}.pkl"
    if not pkl_path.exists():
        with open(pkl_path, "wb") as fh:
            pickle.dump({"structures": structs,
                         "ids": [f"b4_{i}" for i in range(len(structs))]}, fh)
        logger.info("wrote %s", pkl_path)

    feats = {"f_R": F_r}
    if not args.no_learned:
        if not Path(args.learned_features).exists():
            sys.exit(f"learned features not found: {args.learned_features} "
                     "(pass --no-learned to run f_R only)")
        df = pd.read_parquet(args.learned_features)
        for col in df.columns:
            if col == "material_id":
                continue
            mat = np.stack(df[col].values)
            ok_l = np.isfinite(mat).all(1)
            if ok_l.sum() < len(mat) // 2:
                logger.warning("%s has %d/%d valid — dropped", col, ok_l.sum(), len(mat))
                continue
            feats[col] = mat
            if not ok_l.all():
                logger.warning("%s: %d invalid rows kept in matrix", col, (~ok_l).sum())
        missing = set(REQUIRED_LEARNED) - set(feats)
        if missing:
            sys.exit(f"learned featurisers missing or dropped: {sorted(missing)}")
    logger.info("descriptors: %s", list(feats))

    # Never silently replace a richer result with a reduced one.
    out = DATA_DIR / f"n4_fps_{args.dataset}{sfx}.json"
    if out.exists() and not args.allow_reduced:
        old = set(json.load(open(out)).get("fps", {}))
        lost = old - set(feats)
        if lost:
            sys.exit(f"{out} contains descriptors {sorted(lost)} that this run "
                     "would drop; refusing to overwrite (use --allow-reduced)")

    n = len(F_r)
    k_max = 1024
    levels = [2 ** i for i in range(1, int(np.log2(k_max)) + 1)]
    rng_label = np.random.default_rng(0)
    results = {"dataset": args.dataset, "n": n, "fps": {}, "gfre": {},
               "diversity": {}, "property_nmae": {}}

    spg = (labels["space_group"].astype(str).values
           if "space_group" in labels.columns
           else np.array([str(s.get_space_group_info()[1]) for s in structs]))
    chem = (labels["chemical_system"].astype(str).values
            if "chemical_system" in labels.columns
            else np.array([s.composition.chemical_system for s in structs]))
    props = {c: labels[c].astype(float).values
             for c in ("energy_above_hull", "dft_band_gap")
             if c in labels.columns}

    for name, F in feats.items():
        order, pick_dist = fps_order(F, k_max, seed=args.seed)
        cov = {str(2 ** i): pick_dist[2 ** i - 1] for i in
               range(1, int(np.log2(k_max)) + 1)}
        results["fps"][name] = {"levels": levels,
                                "coverage": [cov[str(k_)] for k_ in levels]}

        sel = np.asarray(order[:512])
        rest = np.setdiff1d(np.arange(n), sel)
        div = {}
        for tag, arr in (("space_group", spg), ("chemical_system", chem)):
            u_sel = len(np.unique(arr[sel]))
            u_rand = np.median([len(np.unique(arr[rng_label.choice(n, len(sel), replace=False)]))
                                for _ in range(50)])
            div[tag] = {"fps_unique": int(u_sel), "random_median": float(u_rand)}
        results["diversity"][name] = div

        for pname, y in props.items():
            if np.isfinite(y[sel]).sum() < 50:
                continue
            from sklearn.neighbors import KNeighborsRegressor
            sel_ok = sel[np.isfinite(y[sel])]
            rest_ok = rest[np.isfinite(y[rest])]
            reg = KNeighborsRegressor(n_neighbors=10).fit(F[sel_ok], y[sel_ok])
            pred = reg.predict(F[rest_ok])
            nmae = float(np.mean(np.abs(pred - y[rest_ok]))
                         / (np.std(y[rest_ok]) + 1e-12))
            # random-coreset baseline
            nmae_r = []
            for _ in range(10):
                rsel = rng_label.choice(n, len(sel), replace=False)
                rr = np.setdiff1d(np.arange(n), rsel)
                rs_ok = rsel[np.isfinite(y[rsel])]
                rr_ok = rr[np.isfinite(y[rr])]
                reg2 = KNeighborsRegressor(n_neighbors=10).fit(F[rs_ok], y[rs_ok])
                nmae_r.append(float(np.mean(np.abs(reg2.predict(F[rr_ok]) - y[rr_ok]))
                                    / (np.std(y[rr_ok]) + 1e-12)))
            results["property_nmae"].setdefault(name, {})[pname] = {
                "fps": nmae, "random_median": float(np.median(nmae_r))}

    # FPS under the non-Euclidean instantiations of R on the raw tuple:
    # unweighted L_inf (exact R), block-weighted R_w, shell-equalised R_stab
    k_amd = args.k_amd
    w_variants = {
        "r_cheb": np.ones(F_raw.shape[1]),
        "r_w": np.concatenate([[1.0], np.full(k_amd, 0.25), [0.02],
                               np.full(k_amd, 0.01), np.ones(N_GAUSS)]),
        "r_stab": np.concatenate([[1.0], np.arange(1, k_amd + 1, dtype=float)
                                  ** (-1. / 3.), [0.01],
                                  np.full(k_amd, 0.01), np.ones(N_GAUSS)]),
    }
    results["r_variants"] = {}
    for vname, w in w_variants.items():
        order, pick_dist = fps_order(F_raw * w, k_max, seed=args.seed,
                                     metric="cheb")
        cov = {str(2 ** i): pick_dist[2 ** i - 1] for i in
               range(1, int(np.log2(k_max)) + 1)}
        sel = np.asarray(order[:512])
        results["r_variants"][vname] = {
            "coverage": [cov[str(k_)] for k_ in levels],
            "sg_fps_unique": int(len(np.unique(spg[sel]))),
            "chem_fps_unique": int(len(np.unique(chem[sel]))),
        }

    # GFRE: reconstruct each descriptor from every other
    names = list(feats)
    for a in names:
        for b in names:
            if a == b:
                continue
            m = min(len(feats[a]), len(feats[b]))
            results["gfre"][f"{a}->{b}"] = gfre(feats[a][:m], feats[b][:m])

    results["scale"] = args.scale
    with open(out, "w") as fh:
        json.dump(results, fh, indent=1)
    logger.info("Wrote %s", out)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    lab = {"f_R": "$R_{\\mathrm{eucl}}$", "cftd_gnn": "CFTD-GNN",
           "mace_proj128": "MACE (proj.)", "mace_pooled": "MACE (pooled)",
           "ecumetric": "ecumetric"}
    for name, v in results["fps"].items():
        cov = np.asarray(v["coverage"])
        a1.plot(levels, cov / cov[0], "o-", ms=4, label=lab.get(name, name))
    a1.set_xscale("log", base=2)
    a1.set_yscale("log")
    a1.set_xlabel("coreset size")
    a1.set_ylabel("coverage radius / radius at $k=2$")
    a1.legend(fontsize=8); a1.set_title("FPS coverage (normalised)")
    tags = list(results["diversity"])
    x = np.arange(2)
    w = 0.8 / max(len(tags), 1)
    for i, name in enumerate(tags):
        d = results["diversity"][name]
        a2.bar(x + i * w, [d["space_group"]["fps_unique"],
                           d["chemical_system"]["fps_unique"]],
               width=w, label=lab.get(name, name))
    a2.bar(x + len(tags) * w,
           [results["diversity"][tags[0]]["space_group"]["random_median"],
            results["diversity"][tags[0]]["chemical_system"]["random_median"]],
           width=w, color="0.7", label="random")
    a2.set_xticks(x + len(tags) * w / 2)
    a2.set_xticklabels(["space groups", "chem. systems"])
    a2.set_ylabel("unique labels in 512-coreset")
    a2.legend(fontsize=8); a2.set_title("Diversity")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"novelty_n4_fps_{args.dataset}{sfx}.{ext}", dpi=200)


if __name__ == "__main__":
    main()

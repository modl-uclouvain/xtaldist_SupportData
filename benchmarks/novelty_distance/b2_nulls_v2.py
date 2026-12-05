"""N2 null controls v2: CFTD with uninformative identity featurisers, robust version.

Extends b2_nulls.py with:
  - all 6 generators (adds xtalmet_mattergen, xtalmet_diffcsppp)
  - random projection with N_RANDOM_SEEDS seeds × 2 dims (64, 128)
  - 200 half-sample bootstrap for τ intervals over generators
  - per-corruption-family monotonicity (Spearman of score vs level)
  - output to n2_cftd_nulls_v2_lc.json

Usage (xtaldist_env):
  python b2_nulls_v2.py --n-jobs 16 [--n-seeds 20] [--n-bootstrap 200] [--limit-sets N]
Output:
  data/n2_cftd_nulls_v2_lc.json
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
import zlib
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from scipy.spatial.distance import cdist
from scipy.stats import kendalltau, spearmanr

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent.parent / "src"))

from ndutils.ot_metrics import pairwise_euclidean  # noqa: E402
from ndutils.paths import DATA_DIR  # noqa: E402
from b2_cftd_r import cftd_calibration, cftd_score, load_feat_parquet  # noqa: E402
from xtaldist.amd import compute_amd  # noqa: E402
from xtaldist.augmented import build_augmented  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("b2nulls_v2")

GEN_DIR = DATA_DIR / "gen_sets" / "mp20"
FEATS_DIR = DATA_DIR / "features" / "b2_mp20"
NULL_CACHE = DATA_DIR / "n2_null_cache"
OUT = DATA_DIR / "n2_cftd_nulls_v2_lc.json"
PRIOR = DATA_DIR / "n2_cftd_r_mp20_lc_v2.json"
K_AMD = 50
RANDOM_DIMS = [64, 128]  # 64 = original; 128 = GNN identity channel width
VARIANTS = ("gnn", "comp", "amd")  # random handled separately (multi-seed)
GENERATORS = ["xtalmet_adit", "xtalmet_cdvae", "xtalmet_chemeleon",
              "xtalmet_diffcsp", "xtalmet_diffcsppp", "xtalmet_mattergen"]
CORRUPT_FAMILIES = ["gaussian_noise", "lattice_shear", "supercell",
                    "sub_random", "sub_group", "sub_pettifor", "train_leak"]
LEVELS = [f"{x:.2f}" for x in np.linspace(0.0, 1.0, 11)]


def _amd_one(s) -> np.ndarray:
    try:
        aug = build_augmented(s.cart_coords, np.zeros((len(s), 1)), 0.0)
        return compute_amd(s, aug, K_AMD, w_chem=0.0)
    except Exception:
        return np.full(K_AMD, np.nan)


def _comp_one(s) -> np.ndarray:
    v = np.zeros(100)
    for el, frac in s.composition.fractional_composition.items():
        v[el.Z - 1] = frac
    return v


def load_set(name: str, n_jobs: int) -> dict:
    """Identity and quality features for one set, restricted to valid rows."""
    with open(GEN_DIR / f"{name}.pkl", "rb") as fh:
        structs = pickle.load(fh)["structures"]
    cache = NULL_CACHE / f"{name}.npz"
    if cache.exists():
        d = np.load(cache)
        amd, comp = d["amd"], d["comp"]
    else:
        amd = np.array(Parallel(n_jobs=n_jobs)(delayed(_amd_one)(s) for s in structs))
        comp = np.array([_comp_one(s) for s in structs])
        np.savez_compressed(cache, amd=amd, comp=comp)
    feats = load_feat_parquet(FEATS_DIR / f"{name}.parquet")
    rows_g, rows_m, ok = [], [], np.isfinite(amd).all(1)
    for i in range(len(structs)):
        f = feats.get(f"row{i}", {})
        g, m = f.get("cftd_gnn"), f.get("mace_proj128")
        good = g is not None and m is not None and np.isfinite(g).all() and np.isfinite(m).all()
        ok[i] &= good
        rows_g.append(g if good else None)
        rows_m.append(m if good else None)
    keep = np.where(ok)[0]
    return {
        "gnn": np.stack([rows_g[i] for i in keep]),
        "mace": np.stack([rows_m[i] for i in keep]),
        "comp": comp[keep],
        "amd": amd[keep],
        "n": int(len(keep)),
        "seed": zlib.crc32(name.encode()),
    }


def id_costs(a: dict, b: dict) -> dict:
    return {
        "gnn": pairwise_euclidean(a["gnn"], b["gnn"]),
        "comp": pairwise_euclidean(a["comp"], b["comp"]),
        "amd": cdist(a["amd"], b["amd"], "chebyshev"),
    }


def random_id_cost(a: dict, b: dict, dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    proj = rng.normal(size=(a["gnn"].shape[1], dim))
    proj /= np.linalg.norm(proj, axis=0, keepdims=True) + 1e-9
    ra = a["gnn"] @ proj
    rb = b["gnn"] @ proj
    return pairwise_euclidean(ra, rb)


def compute_cftd(g: dict, train: dict, mace_scale: float, norms: dict, cals: dict) -> dict:
    qual = pairwise_euclidean(g["mace"], train["mace"]) / mace_scale / norms["qual"]
    costs = id_costs(g, train)
    out = {}
    for v in VARIANTS:
        out[f"cftd_{v}_n"] = dict(zip(
            ("total", "qual", "mem"),
            cftd_score(costs[v] / norms[v], qual, *cals[v])))
    return out


def compute_cftd_random(g: dict, train: dict, mace_scale: float, norms: dict, cals: dict,
                        dim: int, seed: int) -> float:
    qual = pairwise_euclidean(g["mace"], train["mace"]) / mace_scale / norms["qual"]
    cost = random_id_cost(g, train, dim, seed)
    key = f"random_{dim}"
    total, _, _ = cftd_score(cost / norms[key], qual, *cals[key])
    return total


def half_sample_cftd(g: dict, train: dict, mace_scale: float, norms: dict, cals: dict,
                     n_bootstrap: int, seed_base: int) -> dict:
    """Bootstrap CI by half-sampling the generated set."""
    n = g["n"]
    half = n // 2
    results = {v: [] for v in VARIANTS}
    rng = np.random.default_rng(seed_base)
    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=half, replace=False)
        g_half = {k: (v[idx] if isinstance(v, np.ndarray) else v) for k, v in g.items()}
        g_half["n"] = half
        qual = pairwise_euclidean(g_half["mace"], train["mace"]) / mace_scale / norms["qual"]
        costs = id_costs(g_half, train)
        for v in VARIANTS:
            total, _, _ = cftd_score(costs[v] / norms[v], qual, *cals[v])
            results[v].append(total)
    return {v: {"mean": float(np.mean(results[v])),
                "q05": float(np.percentile(results[v], 5)),
                "q95": float(np.percentile(results[v], 95)),
                "std": float(np.std(results[v]))}
            for v in VARIANTS}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=12)
    ap.add_argument("--n-seeds", type=int, default=20,
                    help="Number of random projection seeds")
    ap.add_argument("--n-bootstrap", type=int, default=200,
                    help="Half-sample bootstrap iterations for tau CI")
    ap.add_argument("--limit-sets", type=int, default=None,
                    help="Limit number of non-calibration sets (for timing)")
    ap.add_argument("--out-tag", default="",
                    help="Suffix to append before .json (for test runs)")
    args = ap.parse_args()

    out_path = DATA_DIR / f"n2_cftd_nulls_v2_lc{args.out_tag}.json"
    if out_path.exists():
        logger.warning("%s already exists; refusing to overwrite", out_path)
        sys.exit(0)

    NULL_CACHE.mkdir(exist_ok=True)

    logger.info("Loading calibration sets...")
    train = load_set("train", args.n_jobs)
    calib = load_set("calib", args.n_jobs)
    mace_scale = float(np.linalg.norm(train["mace"], axis=1).mean())
    qual_cal = pairwise_euclidean(calib["mace"], train["mace"]) / mace_scale

    # Calibrate standard variants
    cal_costs = id_costs(calib, train)
    norms = {v: float(cal_costs[v].mean()) for v in VARIANTS}
    norms["qual"] = float(qual_cal.mean())
    cals = {v: cftd_calibration(cal_costs[v] / norms[v], qual_cal / norms["qual"])
            for v in VARIANTS}
    for v in VARIANTS:
        logger.info("%-10s tau_mem=%.4f tau_qual=%.4f M=%.4f", v, *cals[v])

    # Calibrate random variants (one calibration per dim; seeds don't affect calibration)
    for dim in RANDOM_DIMS:
        key = f"random_{dim}"
        # Use seed=0 for calibration (consistent across sets)
        cal_rand = random_id_cost(calib, train, dim, seed=0)
        norms[key] = float(cal_rand.mean())
        cals[key] = cftd_calibration(cal_rand / norms[key], qual_cal / norms["qual"])
        logger.info("%-10s tau_mem=%.4f tau_qual=%.4f M=%.4f", key, *cals[key])

    # Featurise all sets (serially so each call uses all cores)
    all_names = sorted(p.stem for p in FEATS_DIR.glob("*.parquet")
                       if p.stem not in ("train", "calib"))
    if args.limit_sets:
        all_names = all_names[:args.limit_sets]

    logger.info("Featurising %d sets...", len(all_names))
    for n in all_names:
        load_set(n, args.n_jobs)

    # Score each set
    def work(name):
        g = load_set(name, 1)
        out = {"n": g["n"]}
        # Standard variants
        cftd_out = compute_cftd(g, train, mace_scale, norms, cals)
        out.update(cftd_out)
        # Random variants: N_RANDOM_SEEDS seeds × 2 dims
        for dim in RANDOM_DIMS:
            scores = []
            for s in range(args.n_seeds):
                seed = g["seed"] ^ (dim * 1000 + s)
                scores.append(compute_cftd_random(g, train, mace_scale, norms, cals, dim, seed))
            out[f"cftd_random{dim}_n"] = {
                "scores": scores,
                "mean": float(np.mean(scores)),
                "q05": float(np.percentile(scores, 5)),
                "q95": float(np.percentile(scores, 95)),
                "median": float(np.median(scores)),
            }
        return name, out

    # Per-set and per-generator results are written as they finish, so a
    # resubmission skips completed work.
    score_dir = DATA_DIR / f"n2_null_scores_v2{args.out_tag}"
    score_dir.mkdir(exist_ok=True)

    def work_cached(name):
        dst = score_dir / f"{name}.json"
        if dst.exists():
            return name, json.loads(dst.read_text())
        name, out = work(name)
        dst.write_text(json.dumps(out))
        return name, out

    logger.info("Scoring sets...")
    outs = dict(Parallel(n_jobs=args.n_jobs, verbose=5)(delayed(work_cached)(n) for n in all_names))

    def bootstrap_cached(g_name):
        dst = score_dir / f"{g_name}_bootstrap.json"
        if dst.exists():
            return g_name, json.loads(dst.read_text())
        g = load_set(g_name, 1)
        ci = half_sample_cftd(g, train, mace_scale, norms, cals,
                              args.n_bootstrap, seed_base=g["seed"])
        dst.write_text(json.dumps(ci))
        return g_name, ci

    gens_scored = [g for g in GENERATORS if g in outs]
    logger.info("Computing bootstrap CI for %d generators...", len(gens_scored))
    gen_bootstrap = dict(Parallel(n_jobs=min(args.n_jobs, len(gens_scored)), verbose=5)(
        delayed(bootstrap_cached)(g) for g in gens_scored))
    logger.info("Bootstrap done")

    # Summary statistics
    summary = {}
    gens = [g for g in GENERATORS if g in outs]
    if gens:
        ref_gen = np.array([outs[g]["cftd_gnn_n"]["total"] for g in gens])
        # Standard nulls: τ vs GNN over generators and all sets
        ref_all = np.array([outs[n]["cftd_gnn_n"]["total"] for n in all_names])
        for v in VARIANTS[1:]:  # skip gnn
            x_gen = np.array([outs[g][f"cftd_{v}_n"]["total"] for g in gens])
            x_all = np.array([outs[n][f"cftd_{v}_n"]["total"] for n in all_names])
            summary[v] = {
                "kendall_tau_generators": float(kendalltau(x_gen, ref_gen).statistic),
                "kendall_tau_all_sets": float(kendalltau(x_all, ref_all).statistic),
                "mad_generators": float(np.abs(x_gen - ref_gen).mean()),
            }
        # Random nulls: distribution of τ over seeds
        for dim in RANDOM_DIMS:
            taus = []
            for _ in range(args.n_seeds):
                x_gen_s = np.array([outs[g][f"cftd_random{dim}_n"]["scores"][_] for g in gens
                                    if _ < len(outs[g][f"cftd_random{dim}_n"]["scores"])])
                if len(x_gen_s) == len(gens):
                    taus.append(float(kendalltau(x_gen_s, ref_gen).statistic))
            summary[f"random{dim}"] = {
                "kendall_tau_generators_distribution": taus,
                "kendall_tau_q05": float(np.percentile(taus, 5)) if taus else None,
                "kendall_tau_q95": float(np.percentile(taus, 95)) if taus else None,
                "kendall_tau_median": float(np.median(taus)) if taus else None,
            }
        # R variants from PRIOR file
        if PRIOR.exists():
            with open(PRIOR) as fh:
                prior = json.load(fh)
            pg = prior.get("gen_sets", {})
            shared_gen = [g for g in gens if g in pg]
            if shared_gen:
                ref_sg = np.array([outs[g]["cftd_gnn_n"]["total"] for g in shared_gen])
                for v in ("r_exact", "r_eucl"):
                    key = f"cftd_{v}_n"
                    if key in pg[shared_gen[0]]:
                        x_sg = np.array([pg[g][key]["total"] for g in shared_gen])
                        summary[v] = {
                            "kendall_tau_generators": float(kendalltau(x_sg, ref_sg).statistic),
                            "n_shared_generators": len(shared_gen),
                        }

    # Per-corruption-family monotonicity (Spearman of score vs level per family)
    monotonicity = {}
    for fam in CORRUPT_FAMILIES:
        for v in list(VARIANTS[1:]) + [f"random{d}" for d in RANDOM_DIMS]:
            fam_names = [f"corrupt_{fam}_{l}" for l in LEVELS]
            fam_names = [n for n in fam_names if n in outs]
            if len(fam_names) < 3:
                continue
            levels_num = [float(n.split("_")[-1]) for n in fam_names]
            if v.startswith("random"):
                scores = [outs[n][f"cftd_{v}_n"]["median"] for n in fam_names]
            else:
                scores = [outs[n][f"cftd_{v}_n"]["total"] for n in fam_names]
            rho, pval = spearmanr(levels_num, scores)
            monotonicity.setdefault(fam, {})[v] = {"spearman_rho": float(rho), "pval": float(pval)}

    result = {
        "variants": list(VARIANTS) + [f"random{d}" for d in RANDOM_DIMS],
        "k_amd": K_AMD,
        "random_dims": RANDOM_DIMS,
        "n_random_seeds": args.n_seeds,
        "n_bootstrap": args.n_bootstrap,
        "mace_scale": mace_scale,
        "norms": norms,
        "calibration": {v: dict(zip(("tau_mem", "tau_qual", "m"), cals[v])) for v in cals},
        "summary": summary,
        "gen_bootstrap_ci": gen_bootstrap,
        "corruption_monotonicity": monotonicity,
        "gen_sets": outs,
    }
    with open(out_path, "w") as fh:
        json.dump(result, fh, indent=1)
    logger.info("summary: %s", json.dumps(summary, indent=1))
    logger.info("Wrote %s", out_path)


if __name__ == "__main__":
    main()

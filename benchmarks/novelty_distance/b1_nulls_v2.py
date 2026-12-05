"""N1 null controls v2: TNovD with uninformative featurisers, robust version.

Extends b1_nulls.py with:
  - all 6 generators (adds xtalmet_mattergen, xtalmet_diffcsppp)
  - random projection with N_RANDOM_SEEDS seeds × 2 dims (64, 128)
  - 200 half-sample bootstrap for τ intervals over generators
  - per-corruption-family monotonicity (Spearman of score vs level)
  - output to n1_tnovd_nulls_v2_lc.json

Resumable: each scored set is written to data/n1_null_scores_v2/<name>.json
and skipped when present; the summary JSON is rebuilt from those files.

Usage (xtaldist_env):
  python b1_nulls_v2.py --n-jobs 16 [--n-seeds 20] [--n-bootstrap 200]
Output:
  data/n1_tnovd_nulls_v2_lc.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.spatial.distance import cdist
from scipy.stats import kendalltau, spearmanr

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent.parent / "src"))

from ndutils.ot_metrics import ot_plan, pairwise_euclidean, tnovd, weighted_quantile  # noqa: E402
from ndutils.paths import DATA_DIR  # noqa: E402
from ndutils.structures import load_mp20  # noqa: E402
from b2_nulls import GENERATORS, K_AMD, _amd_one, _comp_one  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("b1nulls_v2")

NULL_CACHE = DATA_DIR / "n2_null_cache"
REF_CACHE = DATA_DIR / "n1_null_cache"
GNN_REF = DATA_DIR / "features" / "n1_gnn"
GNN_B2 = DATA_DIR / "features" / "b2_mp20"
PRIOR = DATA_DIR / "n1_tnovd_r_mp20_lc.json"
VARIANTS = ("gnn", "comp", "amd")  # random handled separately
RANDOM_DIMS = [64, 128]  # 64 = original; 128 = GNN identity channel width
CORRUPT = ["train_leak", "gaussian_noise", "lattice_shear", "supercell",
           "sub_random", "sub_group", "sub_pettifor"]
LEVELS = [f"{x:.2f}" for x in np.linspace(0.0, 1.0, 11)]


def ref_features(split: str, n: int, n_jobs: int) -> dict:
    REF_CACHE.mkdir(exist_ok=True)
    path = REF_CACHE / f"{split}_{n}.npz"
    if path.exists():
        d = np.load(path)
        return {"amd": d["amd"], "comp": d["comp"]}
    structs, _ = load_mp20(split, n=n, seed=42)
    amd = np.array(Parallel(n_jobs=n_jobs)(delayed(_amd_one)(s) for s in structs))
    comp = np.array([_comp_one(s) for s in structs])
    np.savez_compressed(path, amd=amd, comp=comp)
    logger.info("featurised %s_%d (%d ok)", split, n, np.isfinite(amd).all(1).sum())
    return {"amd": amd, "comp": comp}


def gnn_rows(path: Path) -> np.ndarray:
    return np.vstack(pd.read_parquet(path)["cftd_gnn"])


def assemble(name: str, amd, comp, gnn) -> dict:
    ok = np.isfinite(amd).all(1) & np.isfinite(gnn).all(1)
    return {"gnn": gnn[ok], "comp": comp[ok], "amd": amd[ok],
            "n": int(ok.sum()),
            "seed": zlib.crc32(name.encode())}


def set_features(name: str, ev: dict) -> dict:
    if name.endswith("_0.00"):
        return ev
    d = np.load(NULL_CACHE / f"{name}.npz")
    return assemble(name, d["amd"], d["comp"], gnn_rows(GNN_B2 / f"{name}.parquet"))


def cost(v: str, a: dict, b: dict) -> np.ndarray:
    if v == "amd":
        return cdist(a["amd"], b["amd"], "chebyshev")
    return pairwise_euclidean(a[v], b[v])


def random_cost(a: dict, b: dict, dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    proj = rng.normal(size=(a["gnn"].shape[1], dim))
    proj /= np.linalg.norm(proj, axis=0, keepdims=True) + 1e-9
    ra = a["gnn"] @ proj
    rb = b["gnn"] @ proj
    return pairwise_euclidean(ra, rb)


def score_set(name: str, ev: dict, tr: dict, cal: dict, outdir: Path,
              n_seeds: int) -> None:
    dst = outdir / f"{name}.json"
    if dst.exists():
        return
    g = set_features(name, ev)
    out = {"n": g["n"]}
    # Standard variants
    for v in VARIANTS:
        c = cost(v, g, tr)
        tot, qu, me = tnovd(c, ot_plan(c), *cal[v])
        out[v] = {"total": tot, "qual": qu, "mem": me}
        del c
    # Random variants
    for dim in RANDOM_DIMS:
        scores = []
        for s in range(n_seeds):
            seed = g["seed"] ^ (dim * 1000 + s)
            c = random_cost(g, tr, dim, seed)
            tot, _, _ = tnovd(c, ot_plan(c), *cal[f"random_{dim}"])
            scores.append(tot)
            del c
        out[f"random_{dim}"] = {
            "scores": scores,
            "mean": float(np.mean(scores)),
            "q05": float(np.percentile(scores, 5)),
            "q95": float(np.percentile(scores, 95)),
            "median": float(np.median(scores)),
        }
    tmp = dst.with_suffix(".tmp")
    tmp.write_text(json.dumps(out))
    tmp.rename(dst)


def half_sample_block(name: str, ev: dict, tr: dict, cal: dict, start: int, stop: int,
                      outdir: Path) -> None:
    """Half-sample replicates [start, stop) of one generated set; one JSON per block."""
    dst = outdir / f"{name}_boot_{start:03d}_{stop:03d}.json"
    if dst.exists():
        return
    g = set_features(name, ev)
    n = g["n"]
    half = n // 2
    results = {v: [] for v in VARIANTS}
    for b in range(start, stop):
        idx = np.random.default_rng((g["seed"], b)).choice(n, size=half, replace=False)
        g_half = {k: (v[idx] if isinstance(v, np.ndarray) else v) for k, v in g.items()}
        g_half["n"] = half
        for v in VARIANTS:
            c = cost(v, g_half, tr)
            tot, _, _ = tnovd(c, ot_plan(c), *cal[v])
            results[v].append(tot)
            del c
    tmp = dst.with_suffix(".tmp")
    tmp.write_text(json.dumps(results))
    tmp.rename(dst)


def collect_bootstrap(name: str, outdir: Path, n_bootstrap: int, block: int) -> dict | None:
    results = {v: [] for v in VARIANTS}
    for start in range(0, n_bootstrap, block):
        p = outdir / f"{name}_boot_{start:03d}_{min(start + block, n_bootstrap):03d}.json"
        if not p.exists():
            return None
        part = json.loads(p.read_text())
        for v in VARIANTS:
            results[v] += part[v]
    return {v: {"mean": float(np.mean(results[v])),
                "q05": float(np.percentile(results[v], 5)),
                "q95": float(np.percentile(results[v], 95)),
                "std": float(np.std(results[v]))}
            for v in VARIANTS}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=12)
    ap.add_argument("--n-seeds", type=int, default=20)
    ap.add_argument("--n-bootstrap", type=int, default=200)
    ap.add_argument("--limit-sets", type=int, default=None)
    ap.add_argument("--out-tag", default="")
    ap.add_argument("--bootstrap-block", type=int, default=25)
    args = ap.parse_args()

    outdir = DATA_DIR / f"n1_null_scores_v2{args.out_tag}"
    outdir.mkdir(exist_ok=True)
    out_json = DATA_DIR / f"n1_tnovd_nulls_v2_lc{args.out_tag}.json"

    trf = ref_features("train", 20000, args.n_jobs)
    evf = ref_features("val", 5000, args.n_jobs)
    lvl0 = np.load(NULL_CACHE / "corrupt_gaussian_noise_0.00.npz")
    same = np.allclose(lvl0["comp"], evf["comp"]) and np.allclose(
        lvl0["amd"], evf["amd"], equal_nan=True)
    logger.info("eval features equal n2_null_cache level-0 set: %s", same)
    if not same:
        raise SystemExit("eval set does not match the level-0 corrupted set")

    tr = assemble("train_20000", trf["amd"], trf["comp"],
                  gnn_rows(GNN_REF / "train_20000.parquet"))
    ev = assemble("eval_5000", evf["amd"], evf["comp"],
                  gnn_rows(GNN_REF / "eval_5000.parquet"))
    logger.info("train n=%d eval n=%d", tr["n"], ev["n"])

    # Calibration
    cal_path = outdir / "_calibration.json"
    cal = {}
    if cal_path.exists():
        raw = json.loads(cal_path.read_text())
        cal = {k: tuple(v) for k, v in raw.items()}
    else:
        half = tr["n"] // 2
        a = {k: (v[:half] if isinstance(v, np.ndarray) else v) for k, v in tr.items()}
        b = {k: (v[half:] if isinstance(v, np.ndarray) else v) for k, v in tr.items()}

        def calibrate_std(v):
            c_ev = cost(v, ev, tr)
            tau = weighted_quantile(c_ev, ot_plan(c_ev), 0.2)
            del c_ev
            c_tt = cost(v, a, b)
            p = float(ot_plan(c_tt)[c_tt <= tau].sum())
            return v, (float(tau), (1.0 - p) / max(p, 1e-8))

        def calibrate_rand(dim):
            c_ev = random_cost(ev, tr, dim, seed=0)
            tau = weighted_quantile(c_ev, ot_plan(c_ev), 0.2)
            del c_ev
            c_tt = random_cost(a, b, dim, seed=0)
            p = float(ot_plan(c_tt)[c_tt <= tau].sum())
            return f"random_{dim}", (float(tau), (1.0 - p) / max(p, 1e-8))

        cal_items = Parallel(n_jobs=min(4, args.n_jobs))(
            [delayed(calibrate_std)(v) for v in VARIANTS] +
            [delayed(calibrate_rand)(d) for d in RANDOM_DIMS])
        cal = dict(cal_items)
        cal_path.write_text(json.dumps(cal))

    for v in cal:
        logger.info("%-15s tau=%.5f M=%.4f", v, *cal[v])

    names = [f"corrupt_{c}_{l}" for c in CORRUPT for l in LEVELS] + \
        ["clean_test"] + GENERATORS
    if args.limit_sets:
        names = names[:args.limit_sets]

    Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(score_set)(n, ev, tr, cal, outdir, args.n_seeds) for n in names)

    # Bootstrap CI for generator sets: blocks of replicates, each resumable
    logger.info("Computing bootstrap CI for generators...")
    gens_done = [g for g in GENERATORS if (outdir / f"{g}.json").exists()]
    blk = args.bootstrap_block
    Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(half_sample_block)(g, ev, tr, cal, s, min(s + blk, args.n_bootstrap), outdir)
        for g in gens_done for s in range(0, args.n_bootstrap, blk))
    gen_bootstrap = {}
    for g_name in gens_done:
        ci = collect_bootstrap(g_name, outdir, args.n_bootstrap, blk)
        if ci is not None:
            gen_bootstrap[g_name] = ci

    # Collect results
    sets = {}
    for n in names:
        dst = outdir / f"{n}.json"
        if dst.exists():
            sets[n] = json.loads(dst.read_text())

    # Summary statistics
    summary = {}
    gens = [g for g in GENERATORS if g in sets]
    if gens:
        ref = np.array([sets[g]["gnn"]["total"] for g in gens])
        for v in VARIANTS[1:]:
            x = np.array([sets[g][v]["total"] for g in gens])
            summary[v] = {"kendall_tau_generators_vs_gnn": float(kendalltau(x, ref).statistic)}
        for dim in RANDOM_DIMS:
            taus_per_seed = []
            n_seeds = len(sets[gens[0]].get(f"random_{dim}", {}).get("scores", []))
            for s in range(n_seeds):
                x_s = []
                for g in gens:
                    scores = sets[g].get(f"random_{dim}", {}).get("scores", [])
                    if s < len(scores):
                        x_s.append(scores[s])
                if len(x_s) == len(gens):
                    taus_per_seed.append(float(kendalltau(x_s, ref).statistic))
            summary[f"random_{dim}"] = {
                "kendall_tau_distribution": taus_per_seed,
                "kendall_tau_q05": float(np.percentile(taus_per_seed, 5)) if taus_per_seed else None,
                "kendall_tau_q95": float(np.percentile(taus_per_seed, 95)) if taus_per_seed else None,
                "kendall_tau_median": float(np.median(taus_per_seed)) if taus_per_seed else None,
            }
        # R variants from PRIOR file
        if PRIOR.exists():
            prior = json.load(open(PRIOR))
            pg = prior.get("gen_sets", {})
            for v in ("exact_gold", "eucl_gold", "rext_gold"):
                x = []
                r = []
                for g in gens:
                    if g in pg and v in pg[g]:
                        x.append(pg[g][v]["total"])
                        r.append(sets[g]["gnn"]["total"])
                if len(x) >= 2:
                    summary[v] = {"kendall_tau_generators_vs_gnn": float(kendalltau(x, r).statistic)}

    # Per-corruption-family monotonicity
    monotonicity = {}
    for fam in CORRUPT:
        for v in list(VARIANTS[1:]) + [f"random_{d}" for d in RANDOM_DIMS]:
            fam_names = [f"corrupt_{fam}_{l}" for l in LEVELS if f"corrupt_{fam}_{l}" in sets]
            if len(fam_names) < 3:
                continue
            levels_num = [float(n.split("_")[-1]) for n in fam_names]
            if v.startswith("random_"):
                scores = [sets[n][v]["median"] for n in fam_names]
            else:
                scores = [sets[n][v]["total"] for n in fam_names]
            rho, pval = spearmanr(levels_num, scores)
            monotonicity.setdefault(fam, {})[v] = {"spearman_rho": float(rho), "pval": float(pval)}

    result = {
        "variants": list(VARIANTS) + [f"random_{d}" for d in RANDOM_DIMS],
        "k_amd": K_AMD,
        "random_dims": RANDOM_DIMS,
        "n_random_seeds": args.n_seeds,
        "n_bootstrap": args.n_bootstrap,
        "n_train": tr["n"], "n_eval": ev["n"],
        "calibration": {v: {"tau": cal[v][0], "m": cal[v][1]} for v in cal},
        "summary": summary,
        "gen_bootstrap_ci": gen_bootstrap,
        "corruption_monotonicity": monotonicity,
        "gen_sets": sets,
    }
    with open(out_json, "w") as fh:
        json.dump(result, fh, indent=1)
    logger.info("summary: %s", json.dumps(summary))
    logger.info("Wrote %s", out_json)


if __name__ == "__main__":
    main()

"""D1 — head-to-head comparison of R with StructureMatcher.

For each generator set:
  - Build candidate pairs: same reduced formula + 5 R nearest neighbours.
  - Run StructureMatcher at three tolerance settings on each pair.
  - Compute ROC-AUC and PR-AUC (R_eucl distance predicts SM label)
    with bootstrap CIs (B=1000, over generated structures).
  - Report τ* (F1-optimal R_eucl threshold), confusion matrix, novelty rates.
  - Noise-robustness test: perturb SM-matched pairs and measure SM flip rate
    and R_eucl change (written once to n9_noise_lc.json).
  - Timing: SM fit per pair, R featurisation per structure, R dist per pair.
  - Disagreement audit: 50 R-close/SM-mismatch and 50 R-far/SM-match pairs.

Usage (xtaldist_env):
  python b10_structurematcher.py --generator adit --n-jobs 32
Outputs:
  data/n9_structurematcher_{generator}_lc.json
  data/n9_noise_lc.json
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from ndutils.paths import DATA_DIR, FIG_DIR, STATIC_EMB_H5  # noqa: E402
from ndutils.rfeatures import (  # noqa: E402
    N_GAUSS, load_static_embeddings, r_feature_matrix, reucl_z)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("b10")

GEN_SETS_DIR = DATA_DIR / "gen_sets" / "mp20"
N9_CACHE_DIR = DATA_DIR / "n9_cache"
N9_CACHE_DIR.mkdir(exist_ok=True)

GENERATORS = ["adit", "cdvae", "chemeleon", "diffcsp", "mattergen", "diffcsppp"]

TOLERANCES = {
    "default": dict(ltol=0.2, stol=0.3, angle_tol=5),
    "loose":   dict(ltol=0.3, stol=0.5, angle_tol=10),
    "tight":   dict(ltol=0.1, stol=0.1, angle_tol=2),
}
SM_KWARGS = dict(primitive_cell=True, scale=True, attempt_supercell=False)
NOISE_SIGMAS = [0.005, 0.01, 0.02, 0.05, 0.1]
N_NOISE_SEEDS = 10
MAX_PAIRS = 200_000
B_BOOTSTRAP = 1000
K_RNN = 5  # R-nearest neighbours added to candidate pairs
K_AMD = 50
W_CHEM = 0.5


def _load_pkl(path: Path) -> list[Structure]:
    with open(path, "rb") as fh:
        obj = pickle.load(fh)
    if isinstance(obj, dict):
        return obj["structures"]
    return obj  # plain list (e.g. original xtalmet_models/*.pkl)


def _featurize_cached(structs: list[Structure], cache: Path,
                      emb: dict, n_jobs: int) -> tuple[np.ndarray, np.ndarray]:
    """Featurize and cache (lc scale, k=50, w_chem=0.5, full 832-d)."""
    if cache.exists():
        d = np.load(cache)
        return d["rows"], d["ok"]
    logger.info("Featurizing %d structures ...", len(structs))
    rows = r_feature_matrix(structs, emb, k=K_AMD, w_chem=W_CHEM,
                            scale="lc", n_jobs=n_jobs)
    ok = np.isfinite(rows).all(1)
    np.savez_compressed(cache, rows=rows, ok=ok)
    return rows, ok


SM_TIMEOUT_S = 60


class _SMTimeout(BaseException):
    """BaseException so pymatgen's internal ``except Exception`` cannot swallow it."""


def _sm_fit_timed(a: Structure, b: Structure, sm_kw: dict,
                  timeout: int = SM_TIMEOUT_S) -> int:
    """StructureMatcher.fit with a wall-time limit: 1 match, 0 no match, -1 timeout, -2 error."""
    import signal

    def _raise(signum, frame):
        raise _SMTimeout

    old = signal.signal(signal.SIGALRM, _raise)
    signal.alarm(timeout)
    try:
        return int(bool(StructureMatcher(**sm_kw).fit(a, b)))
    except _SMTimeout:
        return -1
    except Exception:
        return -2
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def _sm_match(gen_s: Structure, train_s: Structure, tol: dict) -> bool:
    """True if StructureMatcher at given tolerance settings reports a match."""
    sm = StructureMatcher(**tol, **SM_KWARGS)
    try:
        return bool(sm.fit(gen_s, train_s))
    except Exception:
        return False


def _build_candidate_pairs(
    gen_structs, train_structs,
    gen_feats, train_feats, gen_ok, train_ok,
    rng: np.random.Generator
) -> list[tuple[int, int, bool]]:
    """Return list of (gen_idx, train_idx, same_formula) up to MAX_PAIRS."""
    # Composition index: reduced formula -> sorted list of train indices
    comp_idx: dict[str, list[int]] = {}
    for i, s in enumerate(train_structs):
        if not train_ok[i]:
            continue
        f = s.composition.reduced_formula
        comp_idx.setdefault(f, []).append(i)

    pairs: list[tuple[int, int, bool]] = []

    # R nearest neighbours using Euclidean distance on z-scored features
    mu = np.nanmean(train_feats[train_ok], axis=0)
    sd = np.nanstd(train_feats[train_ok], axis=0) + 1e-12
    train_z = (train_feats - mu) / sd
    train_z[~train_ok] = np.nan

    for gi in range(len(gen_structs)):
        if not gen_ok[gi]:
            continue
        s = gen_structs[gi]
        formula = s.composition.reduced_formula

        # same-formula train structures
        same = comp_idx.get(formula, [])
        for ti in same:
            pairs.append((gi, ti, True))

        # K_RNN R nearest (regardless of formula)
        gf = (gen_feats[gi] - mu) / sd
        dists = np.nansum((train_z - gf) ** 2, axis=1)
        dists[~train_ok] = np.inf
        nn = np.argsort(dists)[:K_RNN]
        for ti in nn:
            if ti not in same:
                # label as same_formula=True only if formulas match
                sf = train_structs[ti].composition.reduced_formula == formula
                pairs.append((gi, int(ti), sf))

    if len(pairs) > MAX_PAIRS:
        logger.info("Subsampling %d pairs to %d", len(pairs), MAX_PAIRS)
        idx = rng.choice(len(pairs), MAX_PAIRS, replace=False)
        pairs = [pairs[i] for i in idx]
    return pairs


def _roc_bootstrap(r_dists: np.ndarray, labels: np.ndarray,
                   gen_indices: np.ndarray, n_gen: int,
                   B: int = B_BOOTSTRAP, seed: int = 42
                   ) -> dict:
    """Bootstrap ROC-AUC and PR-AUC CIs over generated structures."""
    from sklearn.metrics import roc_auc_score, average_precision_score
    rng = np.random.default_rng(seed)
    scores = -r_dists  # higher score = more likely a match

    # point estimates
    roc = float(roc_auc_score(labels, scores))
    pr = float(average_precision_score(labels, scores))

    roc_b, pr_b = [], []
    for _ in range(B):
        gi_b = rng.integers(0, n_gen, n_gen)
        mask = np.isin(gen_indices, gi_b)
        if mask.sum() < 10 or labels[mask].sum() < 2:
            continue
        try:
            roc_b.append(roc_auc_score(labels[mask], scores[mask]))
            pr_b.append(average_precision_score(labels[mask], scores[mask]))
        except Exception:
            pass

    return {
        "roc_auc": roc, "pr_auc": pr,
        "roc_auc_ci": [float(np.percentile(roc_b, 2.5)),
                       float(np.percentile(roc_b, 97.5))],
        "pr_auc_ci": [float(np.percentile(pr_b, 2.5)),
                      float(np.percentile(pr_b, 97.5))],
    }


def _tau_star(r_dists: np.ndarray, labels: np.ndarray) -> float:
    """R_eucl threshold maximising F1 on the candidate pairs."""
    from sklearn.metrics import f1_score
    best_f1, best_tau = -1.0, 0.5
    for tau in np.percentile(r_dists, np.linspace(1, 99, 199)):
        pred = (r_dists <= tau).astype(int)
        if pred.sum() == 0:
            continue
        f = f1_score(labels, pred, zero_division=0.0)
        if f > best_f1:
            best_f1, best_tau = f, float(tau)
    return best_tau


def _novelty_rate_sm(labels_per_gen: dict[int, bool]) -> float:
    """Fraction of generated structures with no SM match in the candidates."""
    n_novel = sum(1 for v in labels_per_gen.values() if not v)
    return n_novel / len(labels_per_gen) if labels_per_gen else float("nan")


def _time_sm(gen_s: list[Structure], train_s: list[Structure], n: int = 200,
             tol: dict | None = None) -> float:
    """Median SM fit time per pair on n sampled pairs (ms)."""
    tol = tol or TOLERANCES["default"]
    sm = StructureMatcher(**tol, **SM_KWARGS)
    rng = np.random.default_rng(0)
    gi = rng.integers(0, len(gen_s), n)
    ti = rng.integers(0, len(train_s), n)
    t0 = time.perf_counter()
    for g, t in zip(gi, ti):
        try:
            sm.fit(gen_s[g], train_s[t])
        except Exception:
            pass
    elapsed = (time.perf_counter() - t0) / n * 1000
    return float(elapsed)


def run_generator(gen_name: str, train_structs: list[Structure],
                  train_feats: np.ndarray, train_ok: np.ndarray,
                  emb: dict, args) -> dict:
    """Run the full D1 pipeline for one generator."""
    gen_path = GEN_SETS_DIR / f"xtalmet_{gen_name}.pkl"
    if not gen_path.exists():
        raise FileNotFoundError(f"Gen set not found: {gen_path}")

    gen_structs = _load_pkl(gen_path)
    logger.info("[%s] %d generated structures", gen_name, len(gen_structs))

    gen_feats, gen_ok = _featurize_cached(
        gen_structs,
        N9_CACHE_DIR / f"gen_{gen_name}_lc.npz",
        emb, args.n_jobs)

    rng = np.random.default_rng(42)
    pairs = _build_candidate_pairs(
        gen_structs, train_structs, gen_feats, train_feats, gen_ok, train_ok, rng)
    logger.info("[%s] %d candidate pairs", gen_name, len(pairs))

    gen_idx = np.array([p[0] for p in pairs])
    train_idx = np.array([p[1] for p in pairs])
    same_formula = np.array([p[2] for p in pairs])

    # R_eucl distances for all pairs
    mu = np.nanmean(train_feats[train_ok], axis=0)
    sd = np.nanstd(train_feats[train_ok], axis=0) + 1e-12
    gf = (gen_feats[gen_idx] - mu) / sd
    tf = (train_feats[train_idx] - mu) / sd
    r_dists = np.sqrt(np.nansum((gf - tf) ** 2, axis=1))

    # StructureMatcher labels (parallelised per pair over default tolerance)
    all_tol_labels: dict[str, np.ndarray] = {}
    sm_status: dict[str, dict] = {}
    for tol_name, tol_kw in TOLERANCES.items():
        logger.info("[%s] running SM '%s' on %d pairs ...",
                    gen_name, tol_name, len(pairs))
        sm_tol = {**tol_kw, **SM_KWARGS}

        ckpt = N9_CACHE_DIR / f"sm_{gen_name}_{tol_name}.npy"
        if ckpt.exists() and len(np.load(ckpt)) == len(pairs):
            codes = np.load(ckpt)
            logger.info("[%s] loaded SM '%s' labels from %s", gen_name, tol_name, ckpt)
        else:
            # StructureMatcher never matches different reduced formulas.
            codes = np.zeros(len(pairs), dtype=np.int8)
            todo = np.where(same_formula)[0]
            res = Parallel(n_jobs=args.n_jobs, backend="loky", batch_size=16)(
                delayed(_sm_fit_timed)(gen_structs[gen_idx[j]],
                                       train_structs[train_idx[j]], sm_tol)
                for j in todo)
            codes[todo] = res
            np.save(ckpt, codes)
        sm_status[tol_name] = {"n_timeout": int((codes == -1).sum()),
                               "n_error": int((codes == -2).sum()),
                               "timeout_s": SM_TIMEOUT_S}
        logger.info("[%s] SM '%s': %d matches, %d timeouts, %d errors",
                    gen_name, tol_name, int((codes == 1).sum()),
                    sm_status[tol_name]["n_timeout"], sm_status[tol_name]["n_error"])
        all_tol_labels[tol_name] = codes == 1

    # ROC / PR-AUC with bootstrap (default tolerance)
    labels_def = all_tol_labels["default"].astype(int)
    auc_res: dict[str, dict] = {}
    for tol_name, lbl in all_tol_labels.items():
        if lbl.sum() < 2:
            logger.warning("[%s] no SM matches at '%s'; skipping AUC",
                           gen_name, tol_name)
            auc_res[tol_name] = {}
            continue
        auc_res[tol_name] = _roc_bootstrap(r_dists, lbl.astype(int),
                                            gen_idx, len(gen_structs))

    # τ* from default labels
    tau_star = _tau_star(r_dists, labels_def)

    # Novelty rates per gen structure (any SM match in candidates)
    novelty: dict[str, float] = {}
    for tol_name, lbl in all_tol_labels.items():
        matched_gen: dict[int, bool] = {}
        for gi, hit in zip(gen_idx, lbl):
            matched_gen[int(gi)] = matched_gen.get(int(gi), False) or bool(hit)
        # pad missing gen indices (structures with no candidates) as novel
        for gi in range(len(gen_structs)):
            if gen_ok[gi] and gi not in matched_gen:
                matched_gen[gi] = False
        novelty[f"sm_{tol_name}"] = _novelty_rate_sm(matched_gen)

    # R-based novelty at τ*
    matched_r: dict[int, bool] = {}
    for gi, d in zip(gen_idx, r_dists):
        matched_r[int(gi)] = matched_r.get(int(gi), False) or bool(d <= tau_star)
    for gi in range(len(gen_structs)):
        if gen_ok[gi] and gi not in matched_r:
            matched_r[gi] = False
    novelty["r_taustar"] = _novelty_rate_sm(matched_r)

    # Confusion matrix at τ* (default tolerance)
    pred = (r_dists <= tau_star).astype(int)
    tp = int(np.sum((pred == 1) & (labels_def == 1)))
    fp = int(np.sum((pred == 1) & (labels_def == 0)))
    fn = int(np.sum((pred == 0) & (labels_def == 1)))
    tn = int(np.sum((pred == 0) & (labels_def == 0)))
    confusion = {"tp": tp, "fp": fp, "fn": fn, "tn": tn}

    # Timing
    logger.info("[%s] timing ...", gen_name)
    t_sm = _time_sm(gen_structs, train_structs, n=200)
    t0 = time.perf_counter()
    r_feature_matrix(gen_structs[:100], emb, k=K_AMD, w_chem=W_CHEM,
                     scale="lc", n_jobs=args.n_jobs)
    t_feat = (time.perf_counter() - t0) / 100 * 1000
    t0 = time.perf_counter()
    n_t = min(10000, len(r_dists))
    _ = np.sqrt(np.nansum((gf[:n_t] - tf[:n_t]) ** 2, axis=1))
    t_rdist = (time.perf_counter() - t0) / n_t * 1000

    # Disagreement audit (automated heuristics)
    r_close_sm_miss = [(i, int(gen_idx[i]), int(train_idx[i]))
                       for i in range(len(pairs))
                       if r_dists[i] <= tau_star and not all_tol_labels["default"][i]]
    r_far_sm_match = [(i, int(gen_idx[i]), int(train_idx[i]))
                      for i in range(len(pairs))
                      if r_dists[i] > tau_star and all_tol_labels["default"][i]]

    def _categorise(pair_list, n_sample=50):
        rng2 = np.random.default_rng(0)
        sample = [pair_list[i] for i in rng2.choice(
            len(pair_list), min(n_sample, len(pair_list)), replace=False)]
        cats = {"n": len(sample), "supercell_or_ordering": 0,
                "same_formula_sm_loose": 0, "other": 0}
        sm_loose = StructureMatcher(**TOLERANCES["loose"], **SM_KWARGS)
        for _, gi, ti in sample:
            gs = gen_structs[gi]
            ts = train_structs[ti]
            # supercell / ordering: same reduced formula but different n_sites
            if (gs.composition.reduced_formula == ts.composition.reduced_formula
                    and len(gs) != len(ts)):
                cats["supercell_or_ordering"] += 1
            elif (gs.composition.reduced_formula == ts.composition.reduced_formula):
                # check if loose SM agrees
                try:
                    if sm_loose.fit(gs, ts):
                        cats["same_formula_sm_loose"] += 1
                    else:
                        cats["other"] += 1
                except Exception:
                    cats["other"] += 1
            else:
                cats["other"] += 1
        return cats

    logger.info("[%s] disagreement audit ...", gen_name)
    audit = {
        "r_close_sm_mismatch": {**_categorise(r_close_sm_miss),
                                 "total": len(r_close_sm_miss)},
        "r_far_sm_match": {**_categorise(r_far_sm_match),
                            "total": len(r_far_sm_match)},
    }

    return {
        "generator": gen_name,
        "n_gen": int(gen_ok.sum()),
        "n_train": int(train_ok.sum()),
        "n_pairs": len(pairs),
        "sm_status": sm_status,
        "auc": auc_res,
        "tau_star": float(tau_star),
        "novelty_rates": {k: float(v) for k, v in novelty.items()},
        "confusion_at_taustar": confusion,
        "timings": {
            "sm_ms_per_pair": t_sm,
            "r_feat_ms_per_struct": float(t_feat),
            "r_dist_ms_per_pair": float(t_rdist),
        },
        "disagreement_audit": audit,
        "scale": "lc",
    }


def run_noise_test(train_structs: list[Structure], train_feats: np.ndarray,
                   train_ok: np.ndarray, emb: dict, args) -> dict:
    """Noise robustness test on SM-matched self-pairs and cross-pairs."""
    # Use first 2000 train structures as the target set for matched pairs
    n_base = min(2000, int(train_ok.sum()))
    base_idx = np.where(train_ok)[0][:n_base]
    base_structs = [train_structs[i] for i in base_idx]

    # Find SM-matched pairs from same set
    logger.info("Building SM-matched pairs for noise test ...")
    sm_def_kw = {**TOLERANCES["default"], **SM_KWARGS}

    matched_pairs: list[tuple[int, int]] = []
    # self-pairs (always a match)
    for i in range(min(2000, n_base)):
        matched_pairs.append((i, i))

    # cross-pairs: within same composition
    comp_groups: dict[str, list[int]] = {}
    for i, s in enumerate(base_structs):
        comp_groups.setdefault(s.composition.reduced_formula, []).append(i)
    rng = np.random.default_rng(0)
    for _, members in comp_groups.items():
        if len(members) < 2:
            continue
        for a, b in zip(members[:-1], members[1:]):
            if len(matched_pairs) >= 2000:
                break
            if _sm_fit_timed(base_structs[a], base_structs[b], sm_def_kw) == 1:
                matched_pairs.append((a, b))
        if len(matched_pairs) >= 2000:
            break

    logger.info("Using %d matched pairs for noise test", len(matched_pairs))
    matched_pairs = matched_pairs[:2000]

    mu = np.nanmean(train_feats[train_ok], axis=0)
    sd = np.nanstd(train_feats[train_ok], axis=0) + 1e-12

    results: dict[float, dict] = {}
    for sigma in NOISE_SIGMAS:
        flip_rates, r_medians, r_p75 = [], [], []
        for seed in range(N_NOISE_SEEDS):
            rng_n = np.random.default_rng(seed)
            flips = 0
            rdists = []
            for ai, bi in matched_pairs[:500]:
                s = base_structs[bi]
                noise = rng_n.normal(0, sigma, (len(s), 3))
                new_coords = s.cart_coords + noise
                s_noisy = Structure(s.lattice, s.species, new_coords,
                                    coords_are_cartesian=True)
                # SM flip
                if _sm_fit_timed(base_structs[ai], s_noisy, sm_def_kw) != 1:
                    flips += 1
                # R distance
                fa = (train_feats[base_idx[ai]] - mu) / sd
                try:
                    fn_arr = r_feature_matrix([s_noisy], emb, k=K_AMD,
                                              w_chem=W_CHEM, scale="lc",
                                              n_jobs=1)
                    fn_z = (fn_arr[0] - mu) / sd
                    rdists.append(float(np.sqrt(np.nansum((fa - fn_z) ** 2))))
                except Exception:
                    pass
            flip_rates.append(flips / 500)
            if rdists:
                r_medians.append(float(np.median(rdists)))
                r_p75.append(float(np.percentile(rdists, 75)))

        results[sigma] = {
            "sm_flip_rate_mean": float(np.mean(flip_rates)),
            "sm_flip_rate_std": float(np.std(flip_rates)),
            "r_eucl_median": float(np.mean(r_medians)) if r_medians else None,
            "r_eucl_p75": float(np.mean(r_p75)) if r_p75 else None,
        }

    return {"n_matched_pairs": len(matched_pairs),
            "results": {str(s): v for s, v in results.items()}}


SC_SIGMAS = [0.0, 1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.1]
SC_CELLS = {"2x1x1": [2, 1, 1], "2x2x2": [2, 2, 2]}
SC_N_BASE = 500
SC_N_SEEDS = 3


def run_supercell_noise(train_structs: list[Structure], train_feats: np.ndarray,
                        train_ok: np.ndarray, emb: dict, args) -> dict:
    """Parent crystal against its coordinate-perturbed supercells.

    Reports the full R_eucl distance, the lattice-free distance (crystal
    scale, crystal shape and Gaussian block only), the jump in log lattice
    scale, and the StructureMatcher verdict with and without supercell search.
    """
    base_idx = np.where(train_ok)[0][:SC_N_BASE]
    sd = np.nanstd(train_feats[train_ok], axis=0) + 1e-12
    lat = np.zeros(train_feats.shape[1], dtype=bool)
    lat[K_AMD + 1:2 * K_AMD + 2] = True  # [log a_lat | lattice shape(k)]
    sm_kw = {False: {**TOLERANCES["default"], **SM_KWARGS},
             True: {**TOLERANCES["default"], **SM_KWARGS, "attempt_supercell": True}}

    out: dict = {"n_base": int(len(base_idx)), "sigmas": SC_SIGMAS, "cells": {}}
    for cname, mult in SC_CELLS.items():
        per_sigma = {}
        for sigma in SC_SIGMAS:
            noisy, parents = [], []
            for seed in range(SC_N_SEEDS if sigma > 0 else 1):
                rng = np.random.default_rng(seed)
                for i in base_idx:
                    sc = train_structs[i].copy()
                    sc.make_supercell(mult)
                    coords = sc.cart_coords + rng.normal(0, sigma, (len(sc), 3))
                    noisy.append(Structure(sc.lattice, sc.species, coords,
                                           coords_are_cartesian=True))
                    parents.append(i)
            parents = np.array(parents)
            f = r_feature_matrix(noisy, emb, k=K_AMD, w_chem=W_CHEM,
                                 scale="lc", n_jobs=args.n_jobs)
            ok = np.isfinite(f).all(1)
            dz = (f - train_feats[parents]) / sd
            d_full = np.sqrt((dz ** 2).sum(1))[ok]
            d_crys = np.sqrt((dz[:, ~lat] ** 2).sum(1))[ok]
            d_loglat = np.abs(f[:, K_AMD + 1] - train_feats[parents, K_AMD + 1])[ok]
            row = {"n": int(ok.sum()),
                   "r_full_median": float(np.median(d_full)),
                   "r_full_p95": float(np.percentile(d_full, 95)),
                   "r_crys_median": float(np.median(d_crys)),
                   "r_crys_p95": float(np.percentile(d_crys, 95)),
                   "dlog_alat_median": float(np.median(d_loglat)),
                   "frac_collapsed": float((d_loglat < 1e-6).mean())}
            for attempt, kw in sm_kw.items():
                codes = np.array(Parallel(n_jobs=args.n_jobs, batch_size=16)(
                    delayed(_sm_fit_timed)(train_structs[i], s2, kw)
                    for i, s2 in zip(parents, noisy)))
                tag = "sm_supercell" if attempt else "sm_default"
                row[f"{tag}_match_rate"] = float((codes == 1).mean())
                row[f"{tag}_n_timeout"] = int((codes == -1).sum())
            per_sigma[str(sigma)] = row
            logger.info("[%s] sigma=%g: %s", cname, sigma, row)
        out["cells"][cname] = per_sigma
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generator", choices=GENERATORS)
    ap.add_argument("--supercell-noise", action="store_true",
                    help="run only the noisy-supercell test")
    ap.add_argument("--n-jobs", type=int, default=32)
    ap.add_argument("--skip-noise", action="store_true",
                    help="skip noise robustness test")
    args = ap.parse_args()
    if not args.supercell_noise and args.generator is None:
        ap.error("--generator is required unless --supercell-noise is given")

    out = (DATA_DIR / "n9_supercell_noise_lc.json" if args.supercell_noise
           else DATA_DIR / f"n9_structurematcher_{args.generator}_lc.json")
    if out.exists():
        logger.warning("%s already exists; refusing to overwrite — "
                       "delete it manually if you want to rerun", out)
        sys.exit(0)

    emb = load_static_embeddings(STATIC_EMB_H5)

    # Load and featurize the training set (cached)
    train_structs = _load_pkl(GEN_SETS_DIR / "train.pkl")
    logger.info("Train set: %d structures", len(train_structs))
    train_feats, train_ok = _featurize_cached(
        train_structs,
        N9_CACHE_DIR / "train_lc.npz",
        emb, args.n_jobs)

    if args.supercell_noise:
        result = run_supercell_noise(train_structs, train_feats, train_ok, emb, args)
        with open(out, "w") as fh:
            json.dump(result, fh, indent=1)
        logger.info("Wrote %s", out)
        return

    result = run_generator(args.generator, train_structs, train_feats,
                           train_ok, emb, args)

    with open(out, "w") as fh:
        json.dump(result, fh, indent=1)
    logger.info("Wrote %s", out)

    # Noise test: written once, keyed by first generator that runs it
    noise_out = DATA_DIR / "n9_noise_lc.json"
    if not args.skip_noise and not noise_out.exists():
        logger.info("Running noise test ...")
        noise = run_noise_test(train_structs, train_feats, train_ok, emb, args)
        with open(noise_out, "w") as fh:
            json.dump(noise, fh, indent=1)
        logger.info("Wrote %s", noise_out)


if __name__ == "__main__":
    main()

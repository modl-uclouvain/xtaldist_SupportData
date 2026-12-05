"""Gaussian-block sidecar featurizer — faithful five-block R.

Computes the a0-scaled ``g_Pettifor`` descriptor (5-sigma expansion of
Eq. gaussian: modified-Pettifor 1-D embedding, kernel denominator
``a_0 sigma*`` with ``a_0 = AMD(1)`` pure geometry) for every structure
set the novelty benchmarks score, and caches each set as
``data/gauss_cache/<name>.npz`` with ``rows``/``ok``.  The a0 anchor is
convention-independent, so one cache serves both the a0 and lc
variants of the benchmark.

Set registry mirrors ``rext_featurize.py`` plus the N3--N6 structure
pkls; ``ndutils.rfeatures.append_gauss`` merges the sidecar onto the
102-d f_R rows by position.

Pure CPU.  Usage (xtaldist_env):
  python gauss_featurize.py --n-jobs 60
"""

from __future__ import annotations

import argparse
import logging
import pickle
import sys
import zlib
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent.parent / "src"))

from ndutils import corruptions as corr  # noqa: E402
from ndutils.paths import DATA_DIR  # noqa: E402
from ndutils.rfeatures import N_GAUSS, gauss_feature  # noqa: E402
from ndutils.structures import load_mp20  # noqa: E402
from xtaldist.amd import compute_amd  # noqa: E402
from xtaldist.augmented import build_augmented  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("gaussfeat")

CACHE = DATA_DIR / "gauss_cache"
GEN_DIR = DATA_DIR / "gen_sets" / "mp20"
N7_DIR = DATA_DIR / "n7_cache_lc"
SEED = 42


def _a0(s) -> float:
    """Nearest-neighbour scale: geometric AMD(1) as in r_descriptor."""
    emb = np.zeros((len(s), 1))
    aug = build_augmented(s.cart_coords, emb, 0.0)
    return float(compute_amd(s, aug, 1, w_chem=0.0)[0])


FORCE = False


def featurize(structs, n_jobs, cache: Path) -> None:
    """Gaussian rows for ``structs``; skips when the cache exists."""
    if ONLY is not None and cache.stem not in ONLY:
        return
    if cache.exists() and not FORCE:
        logger.info("cached %s", cache.name)
        return
    from joblib import Parallel, delayed

    def _one(s):
        try:
            return gauss_feature(s, _a0(s))
        except Exception:
            return None

    reps = Parallel(n_jobs=n_jobs)(delayed(_one)(s) for s in structs)
    ok = np.array([r is not None for r in reps])
    rows = np.full((len(reps), N_GAUSS), np.nan)
    for i, r in enumerate(reps):
        if r is not None:
            rows[i] = r
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, rows=rows, ok=ok)
    logger.info("%s n=%d ok=%d", cache.name, len(reps), int(ok.sum()))


def _pkl_structs(p: Path):
    with open(p, "rb") as fh:
        return pickle.load(fh)["structures"]


ONLY: set[str] | None = None


def _wanted(name: str) -> bool:
    return ONLY is None or name in ONLY


def run(n_jobs: int) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)

    # ── reference + eval base (same sets as rext_featurize) ─────────
    train_s, _ = load_mp20("train", n=20000, seed=SEED)
    featurize(train_s, n_jobs, CACHE / "train_20000.npz")
    train10_s, _ = load_mp20("train", n=10000, seed=SEED)
    featurize(train10_s, n_jobs, CACHE / "train_10000.npz")
    eval_s, _ = load_mp20("val", n=5000, seed=SEED)
    featurize(eval_s, n_jobs, CACHE / "eval_5000.npz")

    # ── every gen_sets/mp20 pkl (corrupt families + generator sets) ──
    pkls = sorted(GEN_DIR.glob("*.pkl"))
    for i, p in enumerate(pkls):
        prefix = "" if p.stem.startswith("corrupt_") else "gen_"
        featurize(_pkl_structs(p), n_jobs, CACHE / f"{prefix}{p.stem}.npz")
        logger.info("[%d/%d] %s done", i + 1, len(pkls), p.stem)

    # ── the two rescore leak levels (same regeneration as B1) ────────
    for lev in (0.10, 0.20):
        rng = np.random.default_rng(
            SEED + 1000 * zlib.crc32(b"train_leak") + int(lev * 100))
        featurize(corr.train_leak(eval_s, train_s, lev, rng), n_jobs,
                  CACHE / f"rescore_train_leak_{lev:.2f}.npz")

    # ── collapse structures (N7) ─────────────────────────────────────
    for p in sorted(N7_DIR.glob("collapse_*_structs.pkl")):
        featurize(_pkl_structs(p), n_jobs,
                  CACHE / f"{p.stem.replace('_structs', '')}.npz")

    # ── N3 equivalent-query sets + held-out novel base ───────────────
    b3 = DATA_DIR / "gen_sets" / "b3"
    for stem in ("equiv_iso", "equiv_sc"):
        featurize(_pkl_structs(b3 / f"{stem}.pkl"), n_jobs,
                  CACHE / f"{stem}.npz")
    novel_s, _ = load_mp20("test", n=5000, seed=SEED)
    featurize(novel_s, n_jobs, CACHE / "mp20_test_5000.npz")

    # ── N4 Alex-MP-20 validation pool (unfiltered, aligned to the
    #    n4_cache npz row order) ──────────────────────────────────────
    from ndutils.structures import load_alex_mp20
    alex_s, _ = load_alex_mp20("val", n=8000, seed=SEED)
    featurize(alex_s, n_jobs, CACHE / "alex_mp20_val_8000.npz")

    # ── N5 polymorph-pair structures ─────────────────────────────────
    featurize(_pkl_structs(DATA_DIR / "t5_3_pair_structures.pkl"),
              n_jobs, CACHE / "n5_pairs.npz")

    # ── N6 retrieval db (unfiltered, aligned to the npz rows) ────────
    db_s, _ = load_alex_mp20("train", n=100000, seed=SEED)
    featurize(db_s, n_jobs, CACHE / "n6_db.npz")
    # perturbed query pkls are dumped unfiltered (before the ok mask)
    n6 = DATA_DIR / "n6_cache"
    for p in sorted(n6.glob("queries_*.pkl")):
        featurize(_pkl_structs(p), n_jobs, CACHE / f"n6_{p.stem}.npz")


def main() -> None:
    global FORCE, ONLY
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=30)
    ap.add_argument("--force", action="store_true",
                    help="recompute even when the cache file exists")
    ap.add_argument("--only", nargs="*", default=None,
                    help="restrict to these cache names (stems)")
    args = ap.parse_args()
    FORCE = args.force
    ONLY = set(args.only) if args.only else None
    run(args.n_jobs)


if __name__ == "__main__":
    main()

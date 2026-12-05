"""Lc-scale featurization driver for the N1--N7 Lc rescoring.

Writes ``scale='lc'`` f_R caches into parallel ``*_lc`` cache dirs so the
rescore scripts can run without re-deriving structures.  Sources are the
same loaders / pkls / deterministic regenerations the a0 runs used:

  n1_cache/mp20_k50_w0.5_lc/
      train_20000.npz      load_mp20('train', 20000, 42)   (N1, N3)
      train_10000.npz      load_mp20('train', 10000, 42)   (N2)
      eval_5000.npz        load_mp20('val',   5000, 42)   (N1)
      calib_5000.npz       same structures as eval_5000    (N2)
      gen_<stem>.npz       all gen_sets/mp20 pkls          (N1 curves, N2)
  n1_rescore_cache_lc/
      train_leak_0.10/0.20.npz   regenerated unfiltered-base leaks (N1)
  n3_cache_lc/
      mp20_novel_5000.npz  load_mp20('test', 5000, 42)
      mp20_equiv_3000.npz  rng(42) -> train subset -> isometry
      mp20_equiv_3000_sc.npz  same subset -> supercell
  n6_cache_lc/
      db_100000_r.npz      load_alex_mp20('train', 100000, 42) (unfiltered)
      q_<sl>_<sp>.npz      from the dumped perturbed-query pkls

Usage (xtaldist_env):
  python lc_refeaturize.py --n-jobs 30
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

from ndutils import corruptions as corr  # noqa: E402
from ndutils.paths import DATA_DIR, STATIC_EMB_H5  # noqa: E402
from ndutils.rfeatures import load_static_embeddings  # noqa: E402
from ndutils.structures import load_mp20  # noqa: E402
from b1_tnovd_r import featurize  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("lcfeat")

GEN_DIR = DATA_DIR / "gen_sets" / "mp20"
K, W, SEED = 50, 0.5, 42


def run(emb, n_jobs: int, etag: str = "", w: float = W,
        parts=("ref", "n3", "rescore", "gensets", "n6")) -> None:
    wtag = "" if w == W else f"_w{w}"
    CACHE_LC = DATA_DIR / "n1_cache" / f"mp20_k50_w{w}{etag}_lc"
    RESCORE_LC = DATA_DIR / f"n1_rescore_cache{wtag}{etag}_lc"
    N3_LC = DATA_DIR / f"n3_cache{wtag}{etag}_lc"
    N6_LC = DATA_DIR / f"n6_cache{wtag}{etag}_lc"
    CACHE_LC.mkdir(parents=True, exist_ok=True)

    if "ref" in parts:
        # ── reference / eval / calib sets ────────────────────────────
        for name, (split, n) in {
            "train_20000": ("train", 20000),
            "train_10000": ("train", 10000),
            "eval_5000": ("val", 5000),
        }.items():
            s, _ = load_mp20(split, n=n, seed=SEED)
            featurize(s, emb, K, w, n_jobs, scale="lc",
                      cache=CACHE_LC / f"{name}.npz")
            logger.info("%s done", name)

        # calib = same loader call as eval (b2 calib_split='val')
        import shutil
        if not (CACHE_LC / "calib_5000.npz").exists():
            shutil.copy(CACHE_LC / "eval_5000.npz", CACHE_LC / "calib_5000.npz")
            logger.info("calib_5000.npz copied from eval_5000.npz")

    if "n3" in parts:
        # ── n3: novel + equivalent sets (rng order identical to b3) ──
        N3_LC.mkdir(exist_ok=True)
        train_s, _ = load_mp20("train", n=20000, seed=SEED)
        rng = np.random.default_rng(SEED)
        equiv_src = [train_s[i] for i in rng.choice(len(train_s), 3000)]
        iso_s = [corr.isometry(s, rng) for s in equiv_src]
        featurize(iso_s, emb, K, w, n_jobs, scale="lc",
                  cache=N3_LC / "mp20_equiv_3000.npz")
        rng = np.random.default_rng(SEED)
        equiv_src = [train_s[i] for i in rng.choice(len(train_s), 3000)]
        sc_s = [corr.make_supercell(s, rng) for s in equiv_src]
        featurize(sc_s, emb, K, w, n_jobs, scale="lc",
                  cache=N3_LC / "mp20_equiv_3000_sc.npz")
        novel_s, _ = load_mp20("test", n=5000, seed=SEED)
        featurize(novel_s, emb, K, w, n_jobs, scale="lc",
                  cache=N3_LC / "mp20_novel_5000.npz")
        logger.info("n3 caches done")

    if "rescore" in parts:
        # ── n1 train_leak 0.10/0.20 on the unfiltered base (b1_rescore
        #    scheme, but featurized under lc) ─────────────────────────
        RESCORE_LC.mkdir(exist_ok=True)
        train_s, _ = load_mp20("train", n=20000, seed=SEED)
        eval_s, _ = load_mp20("val", n=5000, seed=SEED)
        for lev in (0.10, 0.20):
            dst = RESCORE_LC / f"train_leak_{lev:.2f}.npz"
            if dst.exists():
                continue
            rng_c = np.random.default_rng(
                SEED + 1000 * zlib.crc32(b"train_leak") + int(lev * 100))
            cs = corr.train_leak(eval_s, train_s, lev, rng_c)
            featurize(cs, emb, K, w, n_jobs, scale="lc", cache=dst)
            logger.info("train_leak %.2f done", lev)

    if "gensets" in parts:
        # ── all gen_sets pkls -> gen_<stem>.npz ──────────────────────
        pkls = sorted(GEN_DIR.glob("*.pkl"))
        for i, p in enumerate(pkls):
            dst = CACHE_LC / f"gen_{p.stem}.npz"
            if dst.exists():
                continue
            with open(p, "rb") as fh:
                structs = pickle.load(fh)["structures"]
            featurize(structs, emb, K, w, n_jobs, scale="lc", cache=dst)
            logger.info("[%d/%d] %s done", i + 1, len(pkls), p.stem)

    if "n6" in parts:
        # ── n6: unfiltered 100k db + perturbed queries (b6 applies ok_db
        #    itself, so the npz must stay in unfiltered positional order) ──
        N6_LC.mkdir(exist_ok=True)
        from ndutils.structures import load_alex_mp20
        db_s, _ = load_alex_mp20("train", n=100000, seed=SEED)
        featurize(db_s, emb, K, w, n_jobs, scale="lc",
                  cache=N6_LC / "db_100000_r.npz")
        for p in sorted((DATA_DIR / "n6_cache").glob("queries_*.pkl")):
            stem = p.stem.replace("queries_", "q_")
            with open(p, "rb") as fh:
                qs = pickle.load(fh)["structures"]
            featurize(qs, emb, K, w, n_jobs, scale="lc",
                      cache=N6_LC / f"{stem}.npz")
        logger.info("n6 caches done")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=30)
    ap.add_argument("--emb", choices=["mv832", "pettifor"], default="mv832",
                    help="site embedding for the chemical AMD augmentation")
    ap.add_argument("--w-chem", type=float, default=W,
                    help="chemical augmentation weight (0.0 = pure geometry)")
    ap.add_argument("--parts", nargs="*", default=None,
                    choices=["ref", "n3", "rescore", "gensets", "n6"],
                    help="subsets to featurize (default: all)")
    args = ap.parse_args()
    if args.emb == "pettifor":
        from ndutils.rfeatures import _pettifor
        emb, etag = _pettifor(), "_pettifor"
    else:
        emb, etag = load_static_embeddings(STATIC_EMB_H5), ""
    parts = tuple(args.parts) if args.parts else (
        "ref", "n3", "rescore", "gensets", "n6")
    run(emb, args.n_jobs, etag=etag, w=args.w_chem, parts=parts)


if __name__ == "__main__":
    main()

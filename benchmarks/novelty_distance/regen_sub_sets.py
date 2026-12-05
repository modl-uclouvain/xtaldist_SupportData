"""Regenerate sub_random/sub_group corrupted sets under the embedding
vocabulary restriction (Po, At, Rn, Fr, Ra were absent from
global_mean_embeddings.h5, so featurisation silently dropped up to 47%
of rows at full substitution).

Writes:
  data/gen_sets/mp20/corrupt_{sub_random,sub_group}_<lev>.pkl
      corruptions of the *unfiltered* 5000-val set — the scored sets
      (same scheme lc_refeaturize/b2 consume).
  data/corrupted/mp20/{sub_random,sub_group}_<lev>.pkl
      corruptions of the ok-filtered eval set — mirrors what
      ``b1_tnovd_r.py --dump-corrupted`` writes.
  data/n7_cache_lc/collapse_<lev>_structs.pkl
      b7's mode-collapse structures (50 training modes + isometries),
      regenerated deterministically so the learned featurisers can be
      applied to the same sets for the cSUN battery.

Usage (xtaldist_env):
  python regen_sub_sets.py
"""

from __future__ import annotations

import logging
import pickle
import sys
import zlib
from pathlib import Path

import numpy as np
from pymatgen.core import Element

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from ndutils import corruptions as corr  # noqa: E402
from ndutils.paths import DATA_DIR, STATIC_EMB_H5  # noqa: E402
from ndutils.rfeatures import load_static_embeddings  # noqa: E402
from ndutils.structures import load_mp20  # noqa: E402
from b1_tnovd_r import LEVELS, corrupt_set  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("regen_sub")

SEED = 42
SUB_NAMES = ["sub_random", "sub_group"]


def seed_rng(cname: str, lev: float) -> np.random.Generator:
    return np.random.default_rng(
        SEED + 1000 * zlib.crc32(cname.encode()) + int(lev * 100))


def main() -> None:
    emb = load_static_embeddings(STATIC_EMB_H5)
    sub_vocab = {sym for sym in emb if Element(sym).Z <= 92}
    pettifor_scale = corr.load_pettifor_scale()

    eval_s, _ = load_mp20("val", n=5000, seed=SEED)
    train_s, _ = load_mp20("train", n=20000, seed=SEED)
    allowed = ({site.specie.symbol for s in eval_s[:2000] for site in s}
               & set(pettifor_scale.keys()))
    logger.info("sub_vocab %d elements; pettifor allowed %d",
                len(sub_vocab), len(allowed))

    gs_dir = DATA_DIR / "gen_sets" / "mp20"
    corr_dir = DATA_DIR / "corrupted" / "mp20"

    # unfiltered base -> the scored gen_sets pkls.  train_leak 0.00-0.30
    # pkls were stale filtered-base copies; regenerate those too so the
    # whole battery shares the unfiltered 5000-structure base.
    for cname in SUB_NAMES:
        for lev in LEVELS:
            rng = seed_rng(cname, float(lev))
            cs = corrupt_set(eval_s, train_s, cname, float(lev), rng,
                             pettifor_scale, allowed, sub_vocab)
            with open(gs_dir / f"corrupt_{cname}_{lev:.2f}.pkl", "wb") as fh:
                pickle.dump({"structures": cs}, fh)
        logger.info("gen_sets %s regenerated (n=%d)", cname, len(eval_s))
    for lev in [l for l in LEVELS if l < 0.35]:
        rng = seed_rng("train_leak", float(lev))
        cs = corrupt_set(eval_s, train_s, "train_leak", float(lev), rng,
                         pettifor_scale, allowed, sub_vocab)
        with open(gs_dir / f"corrupt_train_leak_{lev:.2f}.pkl", "wb") as fh:
            pickle.dump({"structures": cs}, fh)
    logger.info("gen_sets train_leak 0.00-0.30 regenerated (n=%d)",
                len(eval_s))

    # ok-filtered base -> data/corrupted (mirrors b1 --dump-corrupted)
    ok = np.load(DATA_DIR / "n1_cache" / "mp20_k50_w0.5_lc"
                 / "eval_5000.npz")["ok"]
    eval_ok = [s for s, o in zip(eval_s, ok) if o]
    train_ok_mask = np.load(DATA_DIR / "n1_cache" / "mp20_k50_w0.5_lc"
                            / "train_20000.npz")["ok"]
    train_ok = [s for s, o in zip(train_s, train_ok_mask) if o]
    allowed_f = ({site.specie.symbol for s in eval_ok[:2000] for site in s}
                 & set(pettifor_scale.keys()))
    for cname in SUB_NAMES:
        for lev in LEVELS:
            rng = seed_rng(cname, float(lev))
            cs = corrupt_set(eval_ok, train_ok, cname, float(lev), rng,
                             pettifor_scale, allowed_f, sub_vocab)
            with open(corr_dir / f"{cname}_{lev:.2f}.pkl", "wb") as fh:
                pickle.dump({"structures": cs}, fh)
        logger.info("corrupted %s regenerated (n=%d)", cname, len(eval_ok))

    # ── b7 mode-collapse structures (deterministic regen) ────────────
    # b7: eval = mp20:test (n=5000) filtered by its featurisation mask;
    # modes = 50 ok-filtered train structures via rng(seed+777).
    test_s, _ = load_mp20("test", n=5000, seed=SEED)
    ok_ev7 = np.load(DATA_DIR / "n7_cache_lc" / "mp20_eval_5000.npz")["ok"]
    eval7 = [s for s, o in zip(test_s, ok_ev7) if o]
    rng0 = np.random.default_rng(SEED + 777)
    mode_src = [train_ok[i] for i in rng0.choice(len(train_ok), 50)]
    for lev in LEVELS:
        rng_c = np.random.default_rng(SEED + 31_000 + int(lev * 100))
        n_coll = int(round(float(lev) * len(eval7)))
        gen = list(eval7)
        if n_coll:
            idx = rng_c.choice(len(gen), n_coll, replace=False)
            src = rng_c.choice(len(mode_src), n_coll, replace=True)
            for i, j in zip(idx, src):
                gen[i] = corr.isometry(mode_src[j], rng_c)
        with open(DATA_DIR / "n7_cache_lc"
                  / f"collapse_{lev:.2f}_structs.pkl", "wb") as fh:
            pickle.dump({"structures": gen}, fh)
    logger.info("collapse structure pkls regenerated (n=%d)", len(eval7))


if __name__ == "__main__":
    main()

"""N6 fix — regenerate perturbed query sets and rescore learned retrieval.

The original b6 run scored learned baselines by slicing unperturbed DB
rows (mat[q_idx]) — a self-lookup. This script:

  --dump-queries : replays b6's rng to regenerate the same perturbed
                   query structures and writes
                   data/n6_cache/queries_<sl>_<sp>.pkl for
                   featurize_learned (ids q{i}, db_idx = source db row)
  (default)      : reads data/n6_cache/qfeats/<sl>_<sp>.parquet (output of
                   featurize_learned on those pkls), computes true ranks
                   against data/features/b6_db.parquet, and patches
                   data/n6_retrieval.json + figure in place.

Usage (xtaldist_env):
  python b6_rescore_learned.py --dump-queries
  python b6_rescore_learned.py            # after the GPU featurization
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from ndutils.paths import DATA_DIR, FIG_DIR  # noqa: E402
from b6_retrieval import SIGMA_LAT, SIGMA_POS, perturb  # noqa: E402
from b6_retrieval import learned_retrieval_ranks  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("b6fix")

CACHE = DATA_DIR / "n6_cache"
DB_PKL = CACHE / "db_100000.pkl"
DB_FEATS = DATA_DIR / "features" / "b6_db.parquet"
QFEATS_DIR = CACHE / "qfeats"


def load_db():
    with open(DB_PKL, "rb") as fh:
        return pickle.load(fh)["structures"]


def replay_queries(n_db: int, n_queries: int = 300, seed: int = 42):
    """Identical rng consumption order as b6_retrieval.main()."""
    db_s = load_db()
    assert len(db_s) == n_db, (len(db_s), n_db)
    rng = np.random.default_rng(seed + 5)
    q_idx = rng.choice(n_db, n_queries, replace=False)
    query_src = [db_s[i] for i in q_idx]
    out = {}
    for sl, sp in zip(SIGMA_LAT, SIGMA_POS):
        out[(sl, sp)] = [perturb(s, sl, sp, rng) for s in query_src]
    return q_idx, out


def dump_queries() -> None:
    db_s = load_db()
    q_idx, qsets = replay_queries(len(db_s))
    for (sl, sp), qstructs in qsets.items():
        p = CACHE / f"queries_{sl}_{sp}.pkl"
        with open(p, "wb") as fh:
            pickle.dump({"structures": qstructs,
                         "ids": [f"q{i}" for i in range(len(qstructs))],
                         "db_idx": q_idx.tolist()}, fh)
        logger.info("wrote %s (%d)", p, len(qstructs))


def rescore() -> None:
    db_s = load_db()
    n = len(db_s)
    df = pd.read_parquet(DB_FEATS)
    pos = {}
    for i, mid in enumerate(df["material_id"].astype(str)):
        if mid.startswith("db_"):
            pos[int(mid.split("_", 1)[1])] = i
    learned = {}
    for col in df.columns:
        if col == "material_id":
            continue
        dim = len(df[col].iloc[0])
        mat = np.full((n, dim), np.nan)
        for j, src in pos.items():
            if j < n:
                mat[j] = np.asarray(df[col].iloc[src])
        if np.isfinite(mat).all(1).sum() > n // 2:
            learned[col] = mat
    logger.info("learned DB feature sets: %s", list(learned))

    # recover the true q_idx from any dumped query pkl
    with open(CACHE / f"queries_{SIGMA_LAT[0]}_{SIGMA_POS[0]}.pkl", "rb") as fh:
        q_idx = np.asarray(pickle.load(fh)["db_idx"])

    with open(DATA_DIR / "n6_retrieval.json") as fh:
        results = json.load(fh)

    # restrict to queries whose R featurization succeeded, mirroring
    # b6's ok_q mask (same denominator across metrics in a row)
    q_npz = np.load(CACHE / f"q_{SIGMA_LAT[0]}_{SIGMA_POS[0]}.npz")
    ok_q = np.asarray(q_npz["ok"], bool)

    for row, (sl, sp) in zip(results["levels"], zip(SIGMA_LAT, SIGMA_POS)):
        qp = QFEATS_DIR / f"{sl}_{sp}.parquet"
        if not qp.exists():
            logger.warning("missing %s — learned entries left unchanged", qp)
            continue
        assert row["sigma_lat"] == sl and row["sigma_pos"] == sp
        qdf = pd.read_parquet(qp)
        for name, mat in learned.items():
            if name not in qdf.columns:
                continue
            Q = np.stack([np.asarray(v) for v in qdf[name].values])
            row[name] = learned_retrieval_ranks(mat, Q, q_idx, ok_q)
        logger.info("level %s/%s: %s", sl, sp,
                    {k: round(v["top1"], 3) for k, v in row.items()
                     if isinstance(v, dict)})

    with open(DATA_DIR / "n6_retrieval.json", "w") as fh:
        json.dump(results, fh, indent=1)
    logger.info("updated %s", DATA_DIR / "n6_retrieval.json")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = [k for k in results["levels"][0]
            if isinstance(results["levels"][0][k], dict)]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    xs = [r["sigma_pos"] for r in results["levels"]]
    for k in keys:
        ax.plot(xs, [r[k]["top10"] for r in results["levels"]],
                "o-", label=k, ms=4)
        ax.plot(xs, [r[k]["mrr"] for r in results["levels"]], "s--", alpha=0.6)
    ax.set_xlabel("positional noise $\\sigma_{pos}$ (Å)")
    ax.set_ylabel("score")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.set_title(f"Perturbed-query retrieval vs 100k DB (n={results['n_db']})")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"novelty_n6_retrieval.{ext}", dpi=200)
    logger.info("figure updated")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-queries", action="store_true")
    args = ap.parse_args()
    if args.dump_queries:
        dump_queries()
    else:
        rescore()


if __name__ == "__main__":
    main()

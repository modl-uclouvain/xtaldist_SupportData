"""N8 (B8) — Throughput audit.

Measures, per featurizer:
  featurization  structures/s (single-core timing of the sequential part,
                 plus the parallel rate at --n-jobs)
  pairwise cost  pairs/s for the distance computation (segwise L-inf for
                 exact-R; BLAS euclidean for feature vectors)
  OT solve       seconds for ot.emd at scales {1k, 5k, 10k}

Usage (xtaldist_env):
  python b8_throughput.py
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from ndutils.ot_metrics import ot_plan, pairwise_euclidean  # noqa: E402
from ndutils.paths import DATA_DIR, STATIC_EMB_H5  # noqa: E402
from ndutils.rfeatures import f_r_vector, load_static_embeddings, r_descriptor  # noqa: E402
from ndutils.structures import load_mp20  # noqa: E402
from b1_tnovd_r import featurize, segwise_linf_cost  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("b8")


def main() -> None:
    emb = load_static_embeddings(STATIC_EMB_H5)
    structs, _ = load_mp20("val", n=2000)
    structs = structs[:200]
    out = {"k_amd": 50, "w_chem": 0.5}

    # featurization rate (parallel)
    for nj in (1, 8):
        t0 = time.time()
        F, ok = featurize(structs, emb, 50, 0.5, nj)
        dt = time.time() - t0
        out[f"featurize_njobs{nj}"] = {"structs_per_s": len(structs) / dt,
                                       "seconds": dt}
        logger.info("f_R featurization njobs=%d: %.1f struct/s", nj,
                    len(structs) / dt)

    F = F[ok]
    # pairwise cost rates
    a, b = F[:1000], F[:500]
    t0 = time.time(); segwise_linf_cost(a, b, 50); dt = time.time() - t0
    out["cost_exact_R"] = {"pairs_per_s": a.shape[0] * b.shape[0] / dt,
                           "seconds": dt}
    t0 = time.time(); pairwise_euclidean(a, b); dt = time.time() - t0
    out["cost_eucl"] = {"pairs_per_s": a.shape[0] * b.shape[0] / dt,
                        "seconds": dt}
    logger.info("cost exact-R %.0f pairs/s | eucl %.0f pairs/s",
                out["cost_exact_R"]["pairs_per_s"],
                out["cost_eucl"]["pairs_per_s"])

    # OT solve times
    rng = np.random.default_rng(0)
    for n in (1000, 2000, 5000):
        A = rng.normal(size=(n, 64))
        B = rng.normal(size=(n, 64))
        C = pairwise_euclidean(A, B)
        t0 = time.time(); ot_plan(C); dt = time.time() - t0
        out[f"ot_emd_{n}x{n}"] = {"seconds": dt}
        logger.info("ot.emd %dx%d: %.1f s", n, n, dt)

    outp = DATA_DIR / "n8_throughput.json"
    with open(outp, "w") as fh:
        json.dump(out, fh, indent=1)
    logger.info("Wrote %s", outp)


if __name__ == "__main__":
    main()

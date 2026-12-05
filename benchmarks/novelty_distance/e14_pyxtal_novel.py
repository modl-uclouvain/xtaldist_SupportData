"""E14(b) — synthetic novelty injection via pyxtal.

Generates crystal structures in space groups that are rare in MP-20
train (<10 occurrences) and measures their retrieval gap g_R against
the 20,000-structure train reference, compared with the gap
distribution of the real 5,000-structure eval set.

To isolate *structural* novelty from compositional novelty, each
synthetic structure reuses a real MP-20 train composition, regenerated
in the rare space group.  pyxtal rejects composition x space-group
pairs that violate Wyckoff multiplicities; the sampler retries with
fresh compositions until ``--per-sg`` structures succeed per group.

Outputs
-------
  data/e14_cache/e14_pyxtal_structures.pkl   generated pymatgen Structures
  data/e14_cache/e14_pyxtal_gaps_lc.csv      per-structure gap table
  data/e14_cache/e14_pyxtal_summary_lc.json  medians + Mann-Whitney U

Usage (xtaldist_env, pyxtal installed):
    python e14_pyxtal_novel.py --n-jobs 16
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
from scipy.stats import mannwhitneyu

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from ndutils import csun  # noqa: E402
from ndutils.paths import DATA_DIR, MP20_DIR  # noqa: E402
from ndutils.rfeatures import (  # noqa: E402
    append_gauss, load_static_embeddings, r_feature_matrix,
)
from ndutils.structures import load_mp20  # noqa: E402
from b9_e14_novelty_gaps import linf_cost, csun_cached  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("e14pyxtal")

OUT_DIR = DATA_DIR / "e14_cache"
SEED = 42

# Rare space groups (MP-20 train occurrences < 10), spread across
# crystal systems: orthorhombic, tetragonal, trigonal, hexagonal, cubic.
RARE_SGS = [16, 18, 23, 34, 49, 53, 61,
            76, 79, 89, 98, 105, 112, 118, 130, 142,
            144, 149, 153, 159, 179, 181,
            212, 213, 218, 224]


def train_formulas() -> list[tuple[list[str], list[int], str]]:
    """(species, counts, material_id) tuples from MP-20 train."""
    df = pd.read_csv(MP20_DIR / "train.csv",
                     usecols=["material_id", "pretty_formula", "elements"])
    from pymatgen.core import Composition
    out = []
    for _, r in df.iterrows():
        try:
            c = Composition(r["pretty_formula"])
            els = [e.symbol for e in c.elements]
            cnts = [int(round(c[e])) for e in c.elements]
            if all(n >= 1 for n in cnts) and sum(cnts) <= 30:
                out.append((els, cnts, r["material_id"]))
        except Exception:
            continue
    return out


def compatible_counts(n_species: int, mults: list[int],
                      rng: np.random.Generator) -> list[int]:
    """numIons per species that satisfy the SG's Wyckoff multiplicities.

    Each count is a small multiple of a Wyckoff multiplicity, so the
    species can always be placed on k orbits of that multiplicity.
    Total is kept <= 30 atoms to stay in the MP-20 size range.
    """
    for _ in range(200):
        cnts = [int(rng.choice(mults) * rng.integers(1, 4))
                for _ in range(n_species)]
        if sum(cnts) <= 30:
            return cnts
    return [int(mults[0])] * n_species


def generate(per_sg: int, sgs: list[int], seed: int) -> list[dict]:
    """Generate ``per_sg`` structures per rare SG.

    Species lists are drawn from real MP-20 train compositions; the
    stoichiometries are resampled so the composition is
    Wyckoff-compatible with the target space group.
    """
    from pyxtal import pyxtal
    from pyxtal.symmetry import Group

    formulas = train_formulas()
    rng = np.random.default_rng(seed)
    results, fail_count = [], 0
    for sg in sgs:
        mults = sorted({wp.multiplicity for wp in
                        Group(sg).Wyckoff_positions})
        made = 0
        attempts = 0
        while made < per_sg and attempts < per_sg * 40:
            attempts += 1
            els, _, mid = formulas[rng.integers(len(formulas))]
            cnts = compatible_counts(len(els), mults, rng)
            try:
                x = pyxtal()
                x.from_random(dim=3, group=sg, species=els,
                              numIons=cnts,
                              random_state=int(rng.integers(2**31)))
                s = x.to_pymatgen()
            except Exception:
                fail_count += 1
                continue
            results.append({
                "structure": s,
                "target_sg": sg,
                "formula": "".join(
                    f"{e}{n}" for e, n in zip(els, cnts)),
                "source_id": mid,
            })
            made += 1
        logger.info("SG %d: %d/%d generated (%d attempts)", sg, made,
                    per_sg, attempts)
    logger.info("generated %d structures, %d failed draws",
                len(results), fail_count)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-sg", type=int, default=25,
                    help="structures per rare SG (default 25 -> >600)")
    ap.add_argument("--sgs", type=int, nargs="+", default=RARE_SGS)
    ap.add_argument("--n-jobs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    pkl = OUT_DIR / "e14_pyxtal_structures.pkl"
    if pkl.exists():
        with open(pkl, "rb") as fh:
            recs = pickle.load(fh)
        logger.info("loaded %d cached structures", len(recs))
    else:
        recs = generate(args.per_sg, args.sgs, args.seed)
        with open(pkl, "wb") as fh:
            pickle.dump(recs, fh)

    structs = [r["structure"] for r in recs]

    # ---- reference features -------------------------------------------
    cache = DATA_DIR / "n1_cache" / "mp20_k50_w0.5_lc"
    d = np.load(cache / "train_20000.npz")
    F_tr_a, ok_tr = append_gauss(d["rows"], d["ok"], "train_20000")
    train_s, train_lab = load_mp20("train", n=20000, seed=SEED)
    P_tr_all, A_tr_all, ok_c_tr = csun_cached(train_s, "train_20000",
                                            args.n_jobs)
    keep_tr = ok_tr & ok_c_tr
    F_tr, P_tr, A_tr = (F_tr_a[keep_tr], P_tr_all[keep_tr],
                        A_tr_all[keep_tr])

    # ---- featurise synthetic -------------------------------------------
    emb = load_static_embeddings()
    F_syn = r_feature_matrix(structs, emb, k=50, w_chem=0.5,
                             scale="lc", n_jobs=args.n_jobs)
    P_syn, A_syn, ok_c_syn = csun.csun_vectors(structs, args.n_jobs)
    ok = np.isfinite(F_syn).all(1) & ok_c_syn
    logger.info("featurised %d/%d", ok.sum(), len(structs))

    # ---- gaps -----------------------------------------------------------
    c_exact = linf_cost(F_syn[ok], F_tr)
    e_raw = csun.elm_cost(P_syn[ok], P_tr)
    a_raw = csun.am_cost(A_syn[ok], A_tr)
    w = json.load(open(DATA_DIR / "n1_tnovd_r_mp20_lc.json"))[
        "csun_weights"]
    c_elmam = csun.elmam_cost(e_raw, a_raw, w["w_elm"], w["w_am"])

    g_R = c_exact.min(1)
    g_c = c_elmam.min(1)
    g_elm = csun.norm01(e_raw).min(1)
    g_am = csun.norm01(a_raw).min(1)

    meta = pd.DataFrame(
        recs, columns=["structure", "target_sg", "formula", "source_id"])
    meta = meta[["target_sg", "formula", "source_id"]]
    meta["ok"] = ok
    gaps = meta[ok].copy()
    gaps["g_R"] = g_R
    gaps["g_elmam"] = g_c
    gaps["g_elm"] = g_elm
    gaps["g_am"] = g_am
    gaps.to_csv(OUT_DIR / "e14_pyxtal_gaps_lc.csv", index=False)

    # ---- real-eval reference distribution -------------------------------
    ev = pd.read_csv(OUT_DIR / "e14_gaps_lc.csv")
    u_R = mannwhitneyu(g_R, ev["g_R"], alternative="two-sided")
    u_C = mannwhitneyu(g_c, ev["g_elmam"], alternative="two-sided")
    summary = {
        "n_synthetic": int(len(gaps)),
        "n_sgs": int(gaps["target_sg"].nunique()),
        "sgs": sorted(int(s) for s in gaps["target_sg"].unique()),
        "g_R": {"median_syn": float(np.median(g_R)),
                "median_real": float(ev["g_R"].median()),
                "p95_real": float(ev["g_R"].quantile(0.95)),
                "frac_syn_above_real_p95":
                    float((g_R > ev["g_R"].quantile(0.95)).mean()),
                "mannwhitney_U": float(u_R.statistic),
                "pvalue": float(u_R.pvalue)},
        "g_elmam": {"median_syn": float(np.median(g_c)),
                    "median_real": float(ev["g_elmam"].median()),
                    "frac_syn_above_real_p95":
                        float((g_c > ev["g_elmam"].quantile(0.95)).mean()),
                    "mannwhitney_U": float(u_C.statistic),
                    "pvalue": float(u_C.pvalue)},
        "per_sg_median_g_R": {int(k): float(v) for k, v in
                              gaps.groupby("target_sg")["g_R"]
                              .median().items()},
    }
    with open(OUT_DIR / "e14_pyxtal_summary_lc.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    logger.info("g_R medians: syn %.3f real %.3f | U p=%.2e | "
                "frac syn > real p95: %.2f",
                summary["g_R"]["median_syn"],
                summary["g_R"]["median_real"],
                summary["g_R"]["pvalue"],
                summary["g_R"]["frac_syn_above_real_p95"])
    logger.info("wrote %s", OUT_DIR)


if __name__ == "__main__":
    main()

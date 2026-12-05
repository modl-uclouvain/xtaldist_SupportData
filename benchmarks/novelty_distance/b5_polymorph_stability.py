"""N5 (B5) — Polymorph stability sensitivity.

Recovers T5.3's 1,000 polymorph pairs (deterministic sampling, seed 42)
and tests how much "distance ≈ energy difference" each metric carries —
the implicit-stability claim of the CFTD/ecumetric papers.

Metrics compared (same pairs for all):
  d_amd        AAMD distance (k=50, w_chem=0.5, static 832-d embeddings;
               identical to T5.3's metric)
  d_r          full R tuple metric (log-scale L-infinity, incl. lattice)
  d_chamfer    symmetric Chamfer on 832-d MatterVial node embeddings
  d_emd        EMD (Hungarian / POT) on node embeddings
  d_mv_pool    Euclidean distance on mean-pooled node embeddings
  d_mace       Euclidean distance on MACE-MP-0b3 projected features
               (requires --mace-features parquet from featurize_learned)

Target: |ΔE_hull| between the two polymorphs (Alexandria e_above_hull).

Usage (xtaldist_env):
  python b5_polymorph_stability.py                    # CPU distances + JSON
  python b5_polymorph_stability.py --mace-features data/features/t53_mace.parquet
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent / "elemental_embeddings_benchmarking"))

from ndutils.paths import (  # noqa: E402
    ATOMIC_FEATURES_DIR, ALEX_PARQUET_DIR, DATA_DIR, FIG_DIR,
    POLYMORPH_CACHE, STATIC_EMB_H5, XTALDIST,
)
from ndutils.rfeatures import load_static_embeddings, r_descriptor, r_distance  # noqa: E402
from ndutils.stats import corr_with_ci  # noqa: E402

from utils.polymorph_utils import (  # noqa: E402  (elemental_embeddings_benchmarking utils)
    build_polymorph_cache, load_structures_from_parquets,
    sample_polymorph_pairs_random,
)
from phase5_dynamic_embeddings import (  # noqa: E402
    _chamfer_distance, _emd_distance, load_dynamic_embeddings,
)
from utils.embedding_utils import load_normalization_params  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("b5")

N_PAIRS = 1000
SEED = 42
K_AMD = 50
W_CHEM = 0.5
OUT_JSON = DATA_DIR / "n5_polymorph_stability.json"
STRUCT_PKL = DATA_DIR / "t5_3_pair_structures.pkl"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mace-features", type=Path,
                    default=DATA_DIR / "features" / "t5_3_pairs.parquet",
                    help="MACE features; REQUIRED unless --no-mace")
    ap.add_argument("--no-mace", action="store_true",
                    help="explicitly skip the MACE column (debugging)")
    ap.add_argument("--allow-reduced", action="store_true",
                    help="do not carry over columns from the existing "
                         "output that this run does not compute")
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--k-amd", type=int, default=K_AMD)
    ap.add_argument("--w-chem", type=float, default=W_CHEM)
    ap.add_argument("--scale", choices=["a0", "lc"], default="a0")
    args = ap.parse_args()
    sfx = "" if args.scale == "a0" else "_lc"
    out_json = OUT_JSON.with_name(f"{OUT_JSON.stem}{sfx}.json")

    # ── 1. Reproduce T5.3's pair sampling ────────────────────────────────────
    logger.info("Loading polymorph cache ...")
    cache_df = build_polymorph_cache(ALEX_PARQUET_DIR, POLYMORPH_CACHE)
    pairs_meta = sample_polymorph_pairs_random(
        cache_df, N_PAIRS, min_group_size=2, random_state=SEED)
    logger.info("Sampled %d polymorph pairs.", len(pairs_meta))

    # identical dedup/order to collect_polymorph_data_random
    mat_ids_by_parquet: dict[str, set[str]] = defaultdict(set)
    mat_id_to_formula: dict[str, str] = {}
    for mid_i, mid_j, formula, pq_i, pq_j in pairs_meta:
        mat_ids_by_parquet[pq_i].add(mid_i)
        mat_ids_by_parquet[pq_j].add(mid_j)
        mat_id_to_formula[mid_i] = formula
        mat_id_to_formula[mid_j] = formula

    logger.info("Loading %d structures from %d parquets ...",
                sum(len(v) for v in mat_ids_by_parquet.values()),
                len(mat_ids_by_parquet))
    structures_dict = load_structures_from_parquets(mat_ids_by_parquet,
                                                    ALEX_PARQUET_DIR)

    selected, mat_id_to_idx = [], {}
    for mid in sorted(mat_id_to_formula):
        if mid in structures_dict:
            mat_id_to_idx[mid] = len(selected)
            selected.append((mat_id_to_formula[mid], mid, structures_dict[mid]))

    pairs, seen = [], set()
    for mid_i, mid_j, formula, _, _ in pairs_meta:
        if mid_i not in mat_id_to_idx or mid_j not in mat_id_to_idx:
            continue
        key = (min(mid_i, mid_j), max(mid_i, mid_j))
        if key in seen:
            continue
        seen.add(key)
        pairs.append((mat_id_to_idx[mid_i], mat_id_to_idx[mid_j], formula,
                      mid_i, mid_j))
    logger.info("%d structures, %d usable pairs.", len(selected), len(pairs))

    # dump for GPU featurization (featurize_learned --source pkl:...)
    with open(STRUCT_PKL, "wb") as fh:
        pickle.dump({"structures": [s for _, _, s in selected],
                     "ids": [m for _, m, _ in selected]}, fh)
    logger.info("Wrote %s for the MACE/GNN featurization job.", STRUCT_PKL)

    # ── 2. Energies ──────────────────────────────────────────────────────────
    logger.info("Joining Alexandria e_above_hull ...")
    e_lookup: dict[str, float] = {}
    for pq_name in mat_ids_by_parquet:
        df = pd.read_parquet(ALEX_PARQUET_DIR / pq_name,
                             columns=["mat_id", "e_above_hull"])
        e_lookup.update(dict(zip(df["mat_id"], df["e_above_hull"])))

    pair_mid = [(pi, pj, mid_i, mid_j, f) for pi, pj, f, mid_i, mid_j in pairs]
    dE = np.array([abs(e_lookup.get(a, np.nan) - e_lookup.get(b, np.nan))
                   for _, _, a, b, _ in pair_mid])
    logger.info("Energies found for %d/%d pairs.",
                int(np.isfinite(dE).sum()), len(dE))

    # ── 3. CPU-side distances ────────────────────────────────────────────────
    static_emb = load_static_embeddings(STATIC_EMB_H5)
    structures = [s for _, _, s in selected]
    n = len(structures)

    from xtaldist.io import structure_site_embeddings
    from xtaldist.augmented import build_augmented
    from xtaldist.amd import compute_amd, amd_distance

    logger.info("Computing static AMD + R descriptors ...")

    def _one(s):
        try:
            se = structure_site_embeddings(s, static_emb)
            aug = build_augmented(s.cart_coords, se, args.w_chem)
            return (compute_amd(s, aug, args.k_amd, w_chem=args.w_chem),
                    r_descriptor(s, static_emb, k=args.k_amd,
                                 w_chem=args.w_chem, scale=args.scale))
        except Exception:
            return None

    outs = Parallel(n_jobs=args.n_jobs)(delayed(_one)(s)
                                        for s in structures)
    amd_vecs = [o[0] if o else None for o in outs]
    reps = [o[1] if o else None for o in outs]
    logger.info("  amd/rep done: %d/%d ok",
                sum(o is not None for o in outs), n)

    logger.info("Loading MatterVial node embeddings ...")
    norm_params = load_normalization_params(
        STATIC_EMB_H5.parent / "normalization_params.json")
    node_dict = load_dynamic_embeddings(
        [m for _, m, _ in selected], ATOMIC_FEATURES_DIR, norm_params)
    node_mats = [node_dict.get(m) for _, m, _ in selected]

    mv_pool = [None] * n
    for i, nm in enumerate(node_mats):
        if nm is not None:
            mv_pool[i] = np.asarray(nm).mean(axis=0)

    logger.info("Pairwise distances for %d pairs ...", len(pairs))
    d_amd, d_r, d_ch, d_em, d_mv = [], [], [], [], []
    keep_i, keep_j, keep_f = [], [], []
    for pi, pj, formula, mid_i, mid_j in pairs:
        if (amd_vecs[pi] is None or amd_vecs[pj] is None
                or reps[pi] is None or reps[pj] is None
                or node_mats[pi] is None or node_mats[pj] is None):
            continue
        try:
            d_amd.append(float(amd_distance(amd_vecs[pi], amd_vecs[pj])))
            d_r.append(r_distance(reps[pi], reps[pj]))
            d_ch.append(_chamfer_distance(node_mats[pi], node_mats[pj]))
            d_em.append(_emd_distance(node_mats[pi], node_mats[pj]))
            d_mv.append(float(np.linalg.norm(mv_pool[pi] - mv_pool[pj])))
            keep_i.append(mid_i)
            keep_j.append(mid_j)
            keep_f.append(formula)
        except Exception:
            continue

    keep = [i for i, (a, b) in enumerate(zip(keep_i, keep_j))]
    dE = np.array([abs(e_lookup.get(keep_i[t], np.nan)
                     - e_lookup.get(keep_j[t], np.nan)) for t in keep])
    dists = {
        "d_amd": np.array(d_amd), "d_r": np.array(d_r),
        "d_chamfer": np.array(d_ch), "d_emd": np.array(d_em),
        "d_mv_pool": np.array(d_mv),
    }

    # ── 4. MACE features (optional, from the GPU job parquet) ────────────────
    if not args.no_mace:
        if not Path(args.mace_features).exists():
            sys.exit(f"MACE features not found: {args.mace_features} "
                     "(pass --no-mace to skip)")
        mdf = pd.read_parquet(args.mace_features)
        feat_col = "mace_proj128" if "mace_proj128" in mdf.columns else mdf.columns[1]
        fmap = dict(zip(mdf["material_id"].astype(str), mdf[feat_col]))
        mid_sel = [m for _, m, _ in selected]
        have = sum(m in fmap for m in mid_sel)
        logger.info("MACE features found for %d/%d structures (%s).",
                    have, n, feat_col)
        dm = []
        ok = []
        for a, b in zip(keep_i, keep_j):
            fa, fb = fmap.get(a), fmap.get(b)
            if fa is None or fb is None or not np.isfinite(fa).all() \
                    or not np.isfinite(fb).all():
                dm.append(np.nan)
            else:
                dm.append(float(np.linalg.norm(np.asarray(fa) - np.asarray(fb))))
        dists["d_mace"] = np.array(dm)
    else:
        logger.warning("--no-mace given; MACE column skipped.")

    # ── 5. Correlations + outputs ────────────────────────────────────────────
    results = {"n_pairs": int(len(dE)), "k_amd": args.k_amd,
               "w_chem": args.w_chem, "scale": args.scale, "seed": SEED,
               "pairs": {"dE": dE.tolist(), "formula": keep_f,
                         "mat_id_A": keep_i, "mat_id_B": keep_j},
               "correlations": {}}
    for name, d in dists.items():
        results["pairs"][name] = d.tolist()
        results["correlations"][name] = corr_with_ci(dE, d)
        c = results["correlations"][name]
        logger.info("|dE_hull| vs %-10s : r=%.4f rho=%.4f CI=[%.3f,%.3f] (n=%d)",
                    name, c["pearson_r"], c["spearman_rho"],
                    *c["bootstrap_ci_95"], c["n"])

    out_json.parent.mkdir(parents=True, exist_ok=True)
    # Keep columns this script does not compute (e.g. the block / R_stab
    # columns added by b5_blocks.py) instead of silently dropping them.
    if out_json.exists() and not args.allow_reduced:
        old = json.load(open(out_json))
        kept = sorted(set(old.get("correlations", {})) - set(results["correlations"]))
        for name in kept:
            results["correlations"][name] = old["correlations"][name]
            if name in old.get("pairs", {}):
                results["pairs"][name] = old["pairs"][name]
        if kept:
            logger.info("preserved columns from existing %s: %s", out_json.name, kept)
    with open(out_json, "w") as fh:
        json.dump(results, fh, indent=1)
    logger.info("Wrote %s", out_json)

    # figure: |dE| vs the four key metrics
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [m for m in ("d_r", "d_chamfer", "d_mv_pool", "d_mace")
              if m in dists]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.8),
                             sharey=True)
    if len(panels) == 1:
        axes = [axes]
    labels = {"d_r": r"$d_R$", "d_chamfer": "Chamfer (GNN)",
              "d_mv_pool": "pooled MatterVial", "d_mace": "MACE-MP-0b3"}
    for ax, m in zip(axes, panels):
        mask = np.isfinite(dE) & np.isfinite(dists[m])
        ax.scatter(dists[m][mask], dE[mask], s=4, alpha=0.25, c="0.35")
        c = results["correlations"][m]
        ax.set_xlabel(labels[m])
        ax.set_title(f"$r={c['pearson_r']:.3f}$  $(\\rho={c['spearman_rho']:.3f})$",
                     fontsize=10)
    axes[0].set_ylabel(r"$|\Delta E_{\mathrm{hull}}|$ (eV/atom)")
    fig.suptitle("Polymorph energy differences vs. distance metrics (T5.3 pairs)")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"novelty_n5_stability{sfx}.{ext}", dpi=200)
    logger.info("Figure written to %s",
                FIG_DIR / f"novelty_n5_stability{sfx}.pdf")


if __name__ == "__main__":
    main()

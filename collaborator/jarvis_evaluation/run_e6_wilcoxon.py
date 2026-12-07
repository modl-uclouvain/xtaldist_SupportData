#!/usr/bin/env python3
"""
Post-processing Wilcoxon analysis for E6.

Loads all checkpoint CSVs from the sweep subdirs, identifies the best AAMD
config per property, recomputes per-structure KNN residuals for the winning
configs and all baselines, and runs paired Wilcoxon signed-rank tests.

This script is needed because the sweep jobs time out before reaching the
Wilcoxon step in main(), and residual_store is not persisted across runs.

Usage:
    python run_e6_wilcoxon.py \
        --jarvis-structures data/jarvis_dft_3d_with_structures.csv \
        --jarvis-features data/jarvis_dft_3d_mattervial_features.csv \
        --static-embeddings-dir ../elemental_embeddings_pipeline/elemental_embeddings \
        --subsample-dir results/subsample_10k \
        --gnn-embeddings-path gnn_embeddings/gnn_embeddings_10k.h5 \
        --output-dir results/subsample_10k
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

_HERE = Path(__file__).parent
_REPO_ROOT = _HERE.parent.parent  # xtaldist-dev/
_BENCHMARKS_JARVIS = _REPO_ROOT / "benchmarks" / "jarvis"
_XTALDIST_SRC = _REPO_ROOT / "src"
sys.path.insert(0, str(_BENCHMARKS_JARVIS))
sys.path.insert(0, str(_XTALDIST_SRC))

from jarvis_evaluation import (
    JARVIS_PROPERTIES, load_jarvis_data, load_static_embeddings, load_baselines,
)
from jarvis_utils.distance_utils import (
    build_geometry_and_chem_caches,
    sweep_late_fusion_matrices,
    sweep_matrix_fingerprint_matrices,
    build_candidate_buffers,
    sweep_cross_term_matrices,
    sweep_early_fusion_matrices,
    compute_euclidean_distance_matrix,
    compute_chamfer_distance_matrix,
)
from xtaldist.evaluation.local_metrics import _get_k_nearest_neighbors
from jarvis_utils.stats import paired_wilcoxon
from jarvis_utils.geometry_cache import recommended_alpha_values

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

K_AMD = 50
K_BUFFER = 4 * K_AMD

BASELINE_NAMES = [
    "soap_average", "soap_mu1nu1_pca832", "soap_mu2_z",
    "xrd_pattern", "gnn_chamfer", "mattervial_features",
    "composition_only_global", "composition_only_hull",
    "composition_only_global_pca15", "composition_only_hull_pca15",
    "composition_only_global_nmf15", "composition_only_hull_nmf15",
    "lattice_only", "coulomb_eigen", "coulomb_sorted",
]


def load_all_checkpoints(subsample_dir: Path) -> pd.DataFrame:
    """Concatenate summary_metrics_10k.csv from the main file and all sweep_* subdirs."""
    frames = []

    # Load main summary_metrics_10k.csv if it exists
    main_csv = subsample_dir / "summary_metrics_10k.csv"
    if main_csv.exists():
        df = pd.read_csv(main_csv)
        df["sweep"] = "main"
        frames.append(df)
        logger.info(f"Loaded {len(df)} rows from {main_csv}")

    for d in sorted(subsample_dir.glob("sweep_*/summary_metrics_10k.csv")):
        sweep_name = d.parent.name
        df = pd.read_csv(d)
        df["sweep"] = sweep_name
        frames.append(df)
        logger.info(f"Loaded {len(df)} rows from {d}")
    if not frames:
        raise FileNotFoundError(f"No summary_metrics_10k.csv found under {subsample_dir}/")
    return pd.concat(frames, ignore_index=True)


def identify_best_aamd_per_property(
    all_metrics: pd.DataFrame,
) -> dict[str, str]:
    """For each property, find the AAMD config with lowest k=10 KNN MAE.
    Returns {property: metric_name}."""
    k10 = all_metrics[all_metrics["k"] == 10].copy()
    is_baseline = k10["metric"].isin(BASELINE_NAMES)
    aamd = k10[~is_baseline]
    best = aamd.loc[aamd.groupby("property")["knn_mae"].idxmin()]
    return dict(zip(best["property"], best["metric"]))


def identify_best_aamd_overall(
    all_metrics: pd.DataFrame,
) -> str:
    """Find the single AAMD config with lowest average k=10 KNN MAE across
    all properties. Returns metric_name."""
    k10 = all_metrics[all_metrics["k"] == 10].copy()
    is_baseline = k10["metric"].isin(BASELINE_NAMES)
    aamd = k10[~is_baseline]
    avg_mae = aamd.groupby("metric")["knn_mae"].mean().sort_values()
    return avg_mae.index[0]


def recompute_aamd_distance_matrix(
    metric_name: str,
    structures,
    df,
    static_embeddings,
    baselines,
    n_jobs: int = -1,
) -> np.ndarray | None:
    """Recompute the distance matrix for a given AAMD config name.

    Parses the metric_name to determine fusion mode, embedding source,
    w_chem, norm, char_length, and alpha, then calls the appropriate
    sweep function for that single config.
    """
    # Parse metric_name: xtaldist_{source}_{fusion}_{params}
    # Examples:
    #   xtaldist_hull_late_fusion_w0.50_linf_none
    #   xtaldist_hull_late_fusion_w0.50_linf_a0
    #   xtaldist_global_matrix_fingerprint_w0.50
    #   xtaldist_hull_early_fusion_w0.25_linf
    #   xtaldist_hull_cross_term_alpha0.6936_linf

    parts = metric_name.split("_")
    # source is everything between "xtaldist_" and the fusion mode keyword
    if "late" in parts and "fusion" in parts:
        fusion = "late_fusion"
        idx_fusion = parts.index("fusion")
        source = "_".join(parts[1:idx_fusion-1])  # between xtaldist_ and late_fusion
    elif "matrix" in parts and "fingerprint" in parts:
        fusion = "matrix_fingerprint"
        idx_fp = parts.index("fingerprint")
        source = "_".join(parts[1:idx_fp-1])
    elif "early" in parts and "fusion" in parts:
        fusion = "early_fusion"
        idx_fusion = parts.index("fusion")
        source = "_".join(parts[1:idx_fusion-1])
    elif "cross" in parts and "term" in parts:
        fusion = "cross_term"
        idx_term = parts.index("term")
        source = "_".join(parts[1:idx_term-1])
    else:
        logger.error(f"Cannot parse fusion mode from {metric_name}")
        return None

    logger.info(f"Recomputing distance matrix for {metric_name} (fusion={fusion}, source={source})")

    embedding_sources = {**static_embeddings, **baselines}
    # PCA-15 compressed sources, built exactly as in run_e6_sweep_10k.py
    from run_e6_sweep_10k import _pca_compress_embeddings
    for src_name in ("hull", "global"):
        if src_name in static_embeddings:
            embedding_sources[f"{src_name}_pca15"] = _pca_compress_embeddings(
                static_embeddings[src_name], n_components=15)

    if fusion == "late_fusion":
        # Parse w_chem, norm, char_length
        w_chem = None
        norm = None
        char_length = "none"
        for p in parts:
            if p.startswith("w") and p[1:].replace(".", "").isdigit():
                w_chem = float(p[1:])
            elif p in ("linf", "l2", "l1"):
                norm = p
            elif p in ("a0", "ellc", "none"):
                char_length = p
        if w_chem is None or norm is None:
            logger.error(f"Cannot parse w_chem/norm from {metric_name}")
            return None

        geometry_caches, chem_caches = build_geometry_and_chem_caches(
            structures, embedding_sources, k_amd=K_AMD, n_jobs=n_jobs,
        )
        for config, dm in sweep_late_fusion_matrices(
            geometry_caches, chem_caches,
            w_chem_values=[w_chem], norms=[norm], char_lengths=[char_length],
        ):
            if config["embedding_source"] == source:
                return dm
        logger.error(f"Config not found in sweep output for {metric_name}")
        return None

    elif fusion == "matrix_fingerprint":
        w_chem = None
        for p in parts:
            if p.startswith("w") and p[1:].replace(".", "").isdigit():
                w_chem = float(p[1:])
        if w_chem is None:
            logger.error(f"Cannot parse w_chem from {metric_name}")
            return None

        geometry_caches, chem_caches = build_geometry_and_chem_caches(
            structures, embedding_sources, k_amd=K_AMD, n_jobs=n_jobs,
        )
        for config, dm in sweep_matrix_fingerprint_matrices(
            geometry_caches, chem_caches,
            w_chem_values=[w_chem],
        ):
            if config["embedding_source"] == source:
                return dm
        return None

    elif fusion == "early_fusion":
        w_chem = None
        norm = None
        for p in parts:
            if p.startswith("w") and p[1:].replace(".", "").isdigit():
                w_chem = float(p[1:])
            elif p in ("linf", "l2", "l1"):
                norm = p
        if w_chem is None or norm is None:
            logger.error(f"Cannot parse w_chem/norm from {metric_name}")
            return None

        buffers = build_candidate_buffers(structures, K_BUFFER, n_jobs=n_jobs)
        for config, dm in sweep_early_fusion_matrices(
            structures, buffers, {source: embedding_sources[source]},
            [w_chem], k_amd=K_AMD, norms=[norm], n_jobs=n_jobs,
        ):
            return dm
        return None

    elif fusion == "cross_term":
        alpha = None
        norm = None
        for p in parts:
            if p.startswith("alpha") and p[5:].replace(".", "").replace("-", "").isdigit():
                alpha = float(p[5:])
            elif p in ("linf", "l2", "l1"):
                norm = p
        if alpha is None or norm is None:
            logger.error(f"Cannot parse alpha/norm from {metric_name}")
            return None

        buffers = build_candidate_buffers(structures, K_BUFFER, n_jobs=n_jobs)
        for config, dm in sweep_cross_term_matrices(
            structures, buffers, {source: embedding_sources[source]},
            [alpha], k_amd=K_AMD, norms=[norm], n_jobs=n_jobs,
        ):
            return dm
        return None

    return None


def recompute_baseline_distance_matrix(
    baseline_name: str,
    structures,
    df,
    static_embeddings,
    gnn_embeddings_path: Path | None = None,
    n_jobs: int = -1,
) -> np.ndarray | None:
    """Recompute distance matrix for a baseline method."""
    logger.info(f"Recomputing baseline distance matrix: {baseline_name}")

    if baseline_name == "soap_average":
        from xtaldist.baselines.soap import compute_soap_average_features
        feats = compute_soap_average_features(structures, n_jobs=n_jobs)
        feats = np.nan_to_num(feats, nan=0.0)
        return compute_euclidean_distance_matrix(feats)

    elif baseline_name == "soap_mu1nu1_pca832":
        from xtaldist.baselines.soap import compute_soap_mu1nu1_pca_features
        feats = compute_soap_mu1nu1_pca_features(structures, n_jobs=n_jobs, pca_dim=832)
        feats = np.nan_to_num(feats, nan=0.0)
        return compute_euclidean_distance_matrix(feats)

    elif baseline_name == "soap_mu2_z":
        from xtaldist.baselines.soap import compute_soap_mu2_z_features
        feats = compute_soap_mu2_z_features(structures, n_jobs=n_jobs)
        feats = np.nan_to_num(feats, nan=0.0)
        return compute_euclidean_distance_matrix(feats)

    elif baseline_name == "xrd_pattern":
        from xtaldist.baselines.xrd import compute_xrd_distance_matrix
        return compute_xrd_distance_matrix(structures)

    elif baseline_name == "mattervial_features":
        mv_cols = [c for c in df.columns if any(x in c for x in ["ROOST_", "MEGNet_", "MVL", "ORB_v3_"])]
        if not mv_cols:
            logger.error("No MatterVial feature columns found in df")
            return None
        feats = np.nan_to_num(df[mv_cols].values, nan=0.0)
        return compute_euclidean_distance_matrix(feats)

    elif baseline_name == "gnn_chamfer":
        if gnn_embeddings_path and gnn_embeddings_path.exists():
            with h5py.File(gnn_embeddings_path, 'r') as f:
                valid_mask = f['valid_mask'][:]
                emb_group = f['embeddings']
                node_mats = [emb_group[str(i)][:] if valid_mask[i] else None
                             for i in range(len(valid_mask))]
            return compute_chamfer_distance_matrix(node_mats, n_jobs=n_jobs)
        logger.error("GNN embeddings path not found")
        return None

    elif baseline_name == "composition_only_global":
        vecs = _compute_composition_vectors(structures, static_embeddings["global"])
        return compute_euclidean_distance_matrix(vecs)

    elif baseline_name == "composition_only_hull":
        vecs = _compute_composition_vectors(structures, static_embeddings["hull"])
        return compute_euclidean_distance_matrix(vecs)

    elif baseline_name == "composition_only_global_pca15":
        from sklearn.decomposition import PCA
        elems = list(static_embeddings["global"].keys())
        mat = np.stack([static_embeddings["global"][e] for e in elems])
        n_comp = min(15, mat.shape[0], mat.shape[1])
        pca = PCA(n_components=n_comp, random_state=42)
        reduced = pca.fit_transform(mat)
        pca_emb = {e: reduced[i] for i, e in enumerate(elems)}
        vecs = _compute_composition_vectors(structures, pca_emb)
        return compute_euclidean_distance_matrix(vecs)

    elif baseline_name == "composition_only_hull_pca15":
        from sklearn.decomposition import PCA
        elems = list(static_embeddings["hull"].keys())
        mat = np.stack([static_embeddings["hull"][e] for e in elems])
        n_comp = min(15, mat.shape[0], mat.shape[1])
        pca = PCA(n_components=n_comp, random_state=42)
        reduced = pca.fit_transform(mat)
        pca_emb = {e: reduced[i] for i, e in enumerate(elems)}
        vecs = _compute_composition_vectors(structures, pca_emb)
        return compute_euclidean_distance_matrix(vecs)

    elif baseline_name == "composition_only_global_nmf15":
        from sklearn.decomposition import NMF
        import warnings
        elems = sorted(static_embeddings["global"].keys())
        mat = np.stack([static_embeddings["global"][e] for e in elems])
        n_comp = min(15, mat.shape[0], mat.shape[1])
        shift = mat.min()
        mat_nonneg = mat - shift
        nmf = NMF(n_components=n_comp, init="nndsvda", solver="mu",
                  random_state=42, max_iter=5000, tol=1e-3)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reduced = nmf.fit_transform(mat_nonneg)
        nmf_emb = {e: reduced[i] for i, e in enumerate(elems)}
        vecs = _compute_composition_vectors(structures, nmf_emb)
        return compute_euclidean_distance_matrix(vecs)

    elif baseline_name == "composition_only_hull_nmf15":
        from sklearn.decomposition import NMF
        import warnings
        elems = sorted(static_embeddings["hull"].keys())
        mat = np.stack([static_embeddings["hull"][e] for e in elems])
        n_comp = min(15, mat.shape[0], mat.shape[1])
        shift = mat.min()
        mat_nonneg = mat - shift
        nmf = NMF(n_components=n_comp, init="nndsvda", solver="mu",
                  random_state=42, max_iter=5000, tol=1e-3)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reduced = nmf.fit_transform(mat_nonneg)
        nmf_emb = {e: reduced[i] for i, e in enumerate(elems)}
        vecs = _compute_composition_vectors(structures, nmf_emb)
        return compute_euclidean_distance_matrix(vecs)

    elif baseline_name == "lattice_only":
        return _compute_lattice_only_dm(structures, k_amd=K_AMD)

    elif baseline_name == "coulomb_eigen":
        from xtaldist.baselines.coulomb import compute_coulomb_eigen_features
        feats = compute_coulomb_eigen_features(structures, n_jobs=n_jobs)
        feats = np.nan_to_num(feats, nan=0.0)
        return compute_euclidean_distance_matrix(feats)

    elif baseline_name == "coulomb_sorted":
        from xtaldist.baselines.coulomb import compute_coulomb_sorted_features
        feats = compute_coulomb_sorted_features(structures, n_jobs=n_jobs)
        feats = np.nan_to_num(feats, nan=0.0)
        return compute_euclidean_distance_matrix(feats)

    logger.error(f"Unknown baseline: {baseline_name}")
    return None


def _compute_composition_vectors(structures, elem_emb):
    """Weighted sum of elemental embeddings by stoichiometric count."""
    from pymatgen.core import Composition
    vecs = []
    for s in structures:
        comp = Composition(s.composition.reduced_composition)
        total = sum(comp.values())
        dim = len(next(iter(elem_emb.values())))
        vec = np.zeros(dim, dtype=np.float64)
        for el, count in comp.items():
            sym = el.symbol
            if sym in elem_emb:
                vec += (count / total) * elem_emb[sym]
        vecs.append(vec)
    return np.array(vecs)


def _compute_lattice_only_dm(structures, k_amd=50):
    """Lattice-only AMD distance matrix."""
    from xtaldist.lattice import lattice_amd_primitive
    feats = []
    for s in structures:
        try:
            amd = lattice_amd_primitive(s, k=k_amd)
            feats.append(amd)
        except Exception:
            feats.append(None)
    n = len(feats)
    dm = np.zeros((n, n), dtype=np.float64)
    valid = [i for i, f in enumerate(feats) if f is not None]
    for idx in valid:
        for jdx in valid:
            if idx < jdx:
                d = np.linalg.norm(feats[idx] - feats[jdx])
                dm[idx, jdx] = d
                dm[jdx, idx] = d
    return dm


def compute_residuals_for_config(
    dist_matrix: np.ndarray,
    values: np.ndarray,
    k: int = 10,
) -> np.ndarray:
    """Per-structure absolute KNN residual, same as stats.per_structure_knn_residuals."""
    n = dist_matrix.shape[0]
    valid_mask = ~np.isnan(values)
    residuals = np.full(n, np.nan)
    valid_idx = np.where(valid_mask)[0]
    if len(valid_idx) < k + 2:
        return residuals
    sub_matrix = dist_matrix[np.ix_(valid_idx, valid_idx)]
    neighbor_idx = _get_k_nearest_neighbors(sub_matrix, k)
    y = values[valid_idx]
    preds = y[neighbor_idx].mean(axis=1)
    residuals[valid_idx] = np.abs(preds - y)
    return residuals


def main():
    parser = argparse.ArgumentParser(description="E6 post-processing Wilcoxon analysis")
    parser.add_argument("--jarvis-structures", type=Path, required=True)
    parser.add_argument("--jarvis-features", type=Path, required=True)
    parser.add_argument("--static-embeddings-dir", type=Path, required=True)
    parser.add_argument("--subsample-dir", type=Path, default=_HERE / "results" / "subsample_10k")
    parser.add_argument("--output-dir", type=Path, default=_HERE / "results" / "subsample_10k")
    parser.add_argument("--gnn-embeddings-path", type=Path, default=None)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--k", type=int, default=10, help="K for KNN residuals")
    parser.add_argument("--aamd-configs", nargs="*", default=None,
                        help="explicit AAMD metric names to test (overrides --aamd-mode)")
    parser.add_argument(
        "--aamd-mode", type=str, default="best_per_property",
        choices=["best_per_property", "best_overall", "all"],
        help="Which AAMD configs to test: best per property, single best overall, or all completed.",
    )
    parser.add_argument(
        "--baselines", type=str, nargs="+",
        default=BASELINE_NAMES,
        help="Which baselines to include in Wilcoxon comparisons.",
    )
    args = parser.parse_args()

    # 1. Load all checkpoint CSVs
    logger.info("Loading all checkpoint CSVs...")
    all_metrics = load_all_checkpoints(args.subsample_dir)
    logger.info(f"Total: {len(all_metrics)} rows, {all_metrics['metric'].nunique()} configs")

    # 2. Identify AAMD configs to test
    if args.aamd_configs:
        aamd_configs = list(args.aamd_configs)
        logger.info(f"Explicit AAMD configs: {aamd_configs}")
    elif args.aamd_mode == "best_per_property":
        best_per_prop = identify_best_aamd_per_property(all_metrics)
        aamd_configs = sorted(set(best_per_prop.values()))
        logger.info(f"Best AAMD per property: {len(aamd_configs)} unique configs")
        for c in aamd_configs:
            logger.info(f"  {c}")
    elif args.aamd_mode == "best_overall":
        best = identify_best_aamd_overall(all_metrics)
        aamd_configs = [best]
        logger.info(f"Best AAMD overall: {best}")
    else:
        k10 = all_metrics[all_metrics["k"] == args.k]
        is_baseline = k10["metric"].isin(BASELINE_NAMES)
        aamd_configs = sorted(k10[~is_baseline]["metric"].unique())
        logger.info(f"All AAMD configs: {len(aamd_configs)}")

    # 3. Identify which baselines actually have data
    available_baselines = []
    for b in args.baselines:
        if b in all_metrics["metric"].values:
            available_baselines.append(b)
        else:
            logger.warning(f"Baseline {b} not found in checkpoints; skipping (no data to compare)")
    logger.info(f"Baselines to compare: {available_baselines}")

    # 4. Load data
    locked_jids_path = args.subsample_dir / "locked_subset_jids.json"
    with open(locked_jids_path) as f:
        locked_jids = set(json.load(f)["jids"])
    logger.info(f"Locked subsample size: {len(locked_jids)}")

    df, structures = load_jarvis_data(
        args.jarvis_structures, args.jarvis_features, jid_whitelist=locked_jids,
    )
    logger.info(f"Loaded {len(structures)} structures")

    static_embeddings = load_static_embeddings(args.static_embeddings_dir)
    baselines = load_baselines()

    # 5. Recompute distance matrices + residuals for each AAMD config
    aamd_residuals: dict[str, dict[str, np.ndarray]] = {}  # {config: {property: residuals}}

    for config_name in aamd_configs:
        dm = recompute_aamd_distance_matrix(
            config_name, structures, df, static_embeddings, baselines, args.n_jobs,
        )
        if dm is None:
            logger.error(f"Failed to recompute DM for {config_name}; skipping")
            continue

        prop_residuals = {}
        for prop in JARVIS_PROPERTIES:
            if prop not in df.columns:
                continue
            values = pd.to_numeric(df[prop], errors="coerce").to_numpy(dtype=np.float64)
            res = compute_residuals_for_config(dm, values, k=args.k)
            if not np.all(np.isnan(res)):
                prop_residuals[prop] = res

        aamd_residuals[config_name] = prop_residuals
        del dm
        gc.collect()
        logger.info(f"Computed residuals for {config_name}: {len(prop_residuals)} properties")

    # 6. Recompute distance matrices + residuals for each baseline
    baseline_residuals: dict[str, dict[str, np.ndarray]] = {}  # {baseline: {property: residuals}}

    for bname in available_baselines:
        try:
            dm = recompute_baseline_distance_matrix(
                bname, structures, df, static_embeddings,
                gnn_embeddings_path=args.gnn_embeddings_path, n_jobs=args.n_jobs,
            )
        except Exception as e:
            logger.warning(f"Baseline {bname} failed to recompute ({e}); skipping")
            dm = None
        if dm is None:
            logger.error(f"Failed to recompute DM for baseline {bname}; skipping")
            continue

        prop_residuals = {}
        for prop in JARVIS_PROPERTIES:
            if prop not in df.columns:
                continue
            values = pd.to_numeric(df[prop], errors="coerce").to_numpy(dtype=np.float64)
            res = compute_residuals_for_config(dm, values, k=args.k)
            if not np.all(np.isnan(res)):
                prop_residuals[prop] = res

        baseline_residuals[bname] = prop_residuals
        del dm
        gc.collect()
        logger.info(f"Computed residuals for baseline {bname}: {len(prop_residuals)} properties")

    # 7. Run paired Wilcoxon tests
    logger.info("Running paired Wilcoxon signed-rank tests...")
    wilcoxon_rows = []

    for aamd_name, aamd_props in aamd_residuals.items():
        for base_name, base_props in baseline_residuals.items():
            common_props = sorted(set(aamd_props.keys()) & set(base_props.keys()))
            for prop in common_props:
                stat, p = paired_wilcoxon(aamd_props[prop], base_props[prop])
                wilcoxon_rows.append({
                    "method_a": aamd_name,
                    "method_b": base_name,
                    "property": prop,
                    "n_paired": int(np.sum(~(np.isnan(aamd_props[prop]) | np.isnan(base_props[prop])))),
                    "statistic": stat,
                    "p_value": p,
                    "aamd_mae": float(np.nanmean(aamd_props[prop])),
                    "baseline_mae": float(np.nanmean(base_props[prop])),
                })

    if wilcoxon_rows:
        wilcoxon_df = pd.DataFrame(wilcoxon_rows)
        wilcoxon_path = args.output_dir / "wilcoxon_pairs.csv"
        wilcoxon_df.to_csv(wilcoxon_path, index=False)
        logger.info(f"Wrote {len(wilcoxon_df)} Wilcoxon comparisons to {wilcoxon_path}")

        # Also write a summary: win/draw/loss per AAMD config vs each baseline
        summary_rows = []
        for aamd_name in aamd_residuals:
            for base_name in baseline_residuals:
                sub = wilcoxon_df[
                    (wilcoxon_df["method_a"] == aamd_name) &
                    (wilcoxon_df["method_b"] == base_name)
                ]
                if sub.empty:
                    continue
                wins = (sub["p_value"] < 0.05) & (sub["aamd_mae"] < sub["baseline_mae"])
                losses = (sub["p_value"] < 0.05) & (sub["aamd_mae"] > sub["baseline_mae"])
                draws = ~(wins | losses)
                summary_rows.append({
                    "method_a": aamd_name,
                    "method_b": base_name,
                    "n_properties": len(sub),
                    "wins_sig": int(wins.sum()),
                    "losses_sig": int(losses.sum()),
                    "draws": int(draws.sum()),
                    "mean_aamd_mae": float(sub["aamd_mae"].mean()),
                    "mean_baseline_mae": float(sub["baseline_mae"].mean()),
                })
        if summary_rows:
            summary_df = pd.DataFrame(summary_rows)
            summary_path = args.output_dir / "wilcoxon_summary.csv"
            summary_df.to_csv(summary_path, index=False)
            logger.info(f"Wrote Wilcoxon summary to {summary_path}")
    else:
        logger.warning("No Wilcoxon comparisons could be computed")

    logger.info("Wilcoxon post-processing complete.")


if __name__ == "__main__":
    main()

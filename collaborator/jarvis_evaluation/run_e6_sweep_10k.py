#!/usr/bin/env python3
"""
E6 sweep driver — locked 10K benchmark arena (paper Sec 4.2, Task 2).

Runs the full (lambda/w_chem, fusion mode, norm, char_length) AAMD grid plus
Tier (b) baselines (SOAP, XRD, dynamic GNN Chamfer, MatterVial features) on
the locked 10K stratified subsample built by ``build_subsample.py``.

For late_fusion / matrix_fingerprint, the periodic-neighbour search is
cached once per structure (see jarvis_utils.geometry_cache /
jarvis_utils.distance_utils.build_geometry_and_chem_caches) and reused
across the entire w_chem x norm x char_length grid, instead of recomputing
it for every combination.

early_fusion / cross_term still recompute per lambda/alpha (Tier 3 caching
deferred, see plan) but now run on the cheap 10K arena instead of full 76K.

Usage:
    python run_e6_sweep_10k.py \
        --jarvis-structures data/jarvis_dft_3d_with_structures.csv \
        --jarvis-features data/jarvis_dft_3d_mattervial_features.csv \
        --static-embeddings-dir ../elemental_embeddings_pipeline/elemental_embeddings \
        --subsample-dir results/subsample_10k \
        --output-dir results/subsample_10k \
        --fusion-modes late_fusion matrix_fingerprint early_fusion cross_term soap xrd gnn_chamfer mattervial_features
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
from scipy.spatial.distance import pdist, squareform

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
from xtaldist.evaluation.local_metrics import (
    knn_regression_error, morans_i, neighborhood_variance, global_monotonicity,
)
from jarvis_utils.stats import bootstrap_ci, paired_wilcoxon, per_structure_knn_residuals
from jarvis_utils.geometry_cache import recommended_alpha_values

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_W_CHEM_VALUES = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
# NOTE: cross_term no longer uses a fixed absolute alpha grid -- a single
# fixed list (e.g. [0.1, 0.5, 1, 2, 5]) is only sensible for O(1)-scale
# embeddings (Pettifor). For raw/un-normalised sources (e.g. 832-D
# MatterVial), alpha=5 can saturate the exp() overflow cap and make the
# neighbour search degenerate. Instead we derive alpha per embedding source
# via jarvis_utils.geometry_cache.recommended_alpha_values, which scales a
# dimensionless multiplier grid by that source's empirical typical pairwise
# embedding distance. DEFAULT_ALPHA_MULTIPLIERS is that dimensionless grid.
DEFAULT_ALPHA_MULTIPLIERS = [0.25, 0.5, 1.0, 2.0, 4.0]
DEFAULT_NORMS = ["linf", "l2", "l1"]
DEFAULT_CHAR_LENGTHS = ["none"]  # add "a0"/"ellc" for the density/bulk-modulus/bandgap/magmom subset
K_AMD = 50
K_BUFFER = 4 * K_AMD  # Tier 3 candidate-buffer size for early_fusion/cross_term (see geometry_cache.py)
DEFAULT_N_BOOT = 1000

# Properties for which the paper explicitly compares a0 vs ellc normalisation.
CHAR_LENGTH_SWEEP_PROPERTIES = {
    "optb88vdw_total_energy",  # proxy for density/packing-sensitive target
    "bulk_modulus_kv",
    "optb88vdw_bandgap",
    "magmom_oszicar",
}


def load_locked_subsample(subsample_dir: Path) -> set[str]:
    lock_path = subsample_dir / "locked_subset_jids.json"
    if not lock_path.exists():
        raise FileNotFoundError(
            f"No locked subsample found at {lock_path}. Run build_subsample.py first."
        )
    with open(lock_path) as f:
        locked = json.load(f)
    return set(locked["jids"])


def append_rows_to_csv(rows: list[dict], csv_path: Path) -> None:
    """Checkpoint helper: append rows to the summary CSV immediately after
    each config is evaluated, so a SLURM timeout doesn't lose all progress.
    Creates the file (with header) on first write."""
    if not rows:
        return
    df_rows = pd.DataFrame(rows)
    write_header = not csv_path.exists()
    df_rows.to_csv(csv_path, mode="a", header=write_header, index=False)


def load_completed_metrics(csv_path: Path) -> set[str]:
    """Resume helper: metric_names already fully written to the summary CSV
    from a previous (timed-out) run of the SAME output subdir.

    A metric is only considered "completed" if it has results for ALL
    JARVIS_PROPERTIES at k=10 (the final step per property).  This prevents
    premature skipping of partially-completed baselines.
    """
    if not csv_path.exists():
        return set()
    try:
        existing = pd.read_csv(csv_path, usecols=["metric", "property", "k"])
        k10 = existing[existing["k"] == 10]
        all_props = set(JARVIS_PROPERTIES)
        completed = set()
        for metric, group in k10.groupby("metric"):
            done_props = set(group["property"].unique())
            if all_props <= done_props:
                completed.add(metric)
        return completed
    except Exception as e:
        logger.warning(f"Could not read existing summary CSV for resume ({e}); starting fresh")
        return set()


def load_completed_props(csv_path: Path) -> set[str]:
    """Resume helper: set of 'metric__property' keys already in the CSV."""
    if not csv_path.exists():
        return set()
    try:
        existing = pd.read_csv(csv_path, usecols=["metric", "property"])
        return set(f"{r.metric}__{r.property}" for r in existing.itertuples())
    except Exception:
        return set()


def evaluate_matrix(
    metric_name: str,
    dist_matrix: np.ndarray,
    df: pd.DataFrame,
    k_values: list[int],
    n_boot: int,
    reference_residuals: dict[str, np.ndarray] | None,
    properties_filter: set[str] | None = None,
    boot_sample_frac: float = 1.0,
    checkpoint_csv: Path | None = None,
    completed_props: set[str] | None = None,
) -> tuple[list[dict], np.ndarray]:
    """
    Compute KNN MAE / Moran's I / neighbourhood variance / global monotonicity
    (+ bootstrap CIs) for every JARVIS property against one distance matrix.
    Returns (rows, per_structure_residual_at_k10) -- the latter is cached so
    the caller can later run paired Wilcoxon tests against other methods.

    ``properties_filter``, if given, restricts evaluation to that subset of
    properties (used for the a0/ellc char_length ablation, which the paper
    scopes to density/bulk_modulus vs bandgap/magmom rather than all 29
    properties).

    ``checkpoint_csv``, if given, appends each property's rows immediately
    after computation so a SLURM timeout doesn't lose progress.
    ``completed_props`` skips properties already in the checkpoint.
    """
    rows = []
    default_k = 10
    residuals_k10 = None
    completed_props = completed_props or set()

    props_to_eval = JARVIS_PROPERTIES if properties_filter is None else [
        p for p in JARVIS_PROPERTIES if p in properties_filter
    ]

    for prop in props_to_eval:
        if prop not in df.columns:
            continue
        prop_key = f"{metric_name}__{prop}"
        if prop_key in completed_props:
            logger.info(f"  [resume] skipping {prop_key}")
            continue
        values = pd.to_numeric(df[prop], errors="coerce").to_numpy(dtype=np.float64)
        valid = ~np.isnan(values)
        if valid.sum() < max(k_values) + 2:
            continue

        for k in k_values:
            def _mae_metric(idx, _k=k, _values=values, _matrix=dist_matrix):
                sub_valid = ~np.isnan(_values[idx])
                if sub_valid.sum() < _k + 2:
                    return np.nan
                sub_idx = idx[sub_valid]
                sub_matrix = _matrix[np.ix_(sub_idx, sub_idx)]
                mae, _ = knn_regression_error(sub_matrix, _values[sub_idx], k=_k)
                return mae

            point, lo, hi = bootstrap_ci(_mae_metric, dist_matrix, n_boot=n_boot, sample_frac=boot_sample_frac)

            row = {
                "metric": metric_name, "property": prop, "k": k,
                "knn_mae": point, "knn_mae_ci_lo": lo, "knn_mae_ci_hi": hi,
            }

            if k == default_k:
                valid_idx = np.where(valid)[0]
                sub_dm = dist_matrix[np.ix_(valid_idx, valid_idx)]
                sub_vals = values[valid_idx]
                mv = neighborhood_variance(sub_dm, sub_vals, k=k)
                mi, mi_p = morans_i(sub_dm, sub_vals)
                rho, rho_p = global_monotonicity(sub_dm, sub_vals)
                row.update({
                    "neighborhood_variance": mv,
                    "morans_i": mi, "morans_i_p": mi_p,
                    "global_monotonicity_rho": rho, "global_monotonicity_p": rho_p,
                })
                residuals_k10 = per_structure_knn_residuals(sub_dm, sub_vals, k=k)

            rows.append(row)

        if checkpoint_csv is not None and rows:
            append_rows_to_csv(rows, checkpoint_csv)
            rows = []  # flushed; don't double-write
            logger.info(f"  {metric_name}: checkpointed {prop}")

    return rows, residuals_k10


def _pca_compress_embeddings(emb_dict: dict[str, np.ndarray], n_components: int = 15) -> dict[str, np.ndarray]:
    """PCA-compress a per-element embedding dictionary."""
    from sklearn.decomposition import PCA
    elems = sorted(emb_dict.keys())
    mat = np.stack([emb_dict[e] for e in elems])
    n_comp = min(n_components, mat.shape[0], mat.shape[1])
    pca = PCA(n_components=n_comp, random_state=42)
    reduced = pca.fit_transform(mat)
    return {e: reduced[i] for i, e in enumerate(elems)}


def _nmf_compress_embeddings(emb_dict: dict[str, np.ndarray], n_components: int = 15) -> dict[str, np.ndarray]:
    """NMF-compress a per-element embedding dictionary (shift to non-negative first)."""
    from sklearn.decomposition import NMF
    import warnings
    elems = sorted(emb_dict.keys())
    mat = np.stack([emb_dict[e] for e in elems])
    n_comp = min(n_components, mat.shape[0], mat.shape[1])
    shift = mat.min()
    mat_nonneg = mat - shift
    nmf = NMF(n_components=n_comp, init="nndsvda", solver="mu",
              random_state=42, max_iter=5000, tol=1e-3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reduced = nmf.fit_transform(mat_nonneg)
    return {e: reduced[i] for i, e in enumerate(elems)}


def selected_embedding_sources(names, static_embeddings, baselines, common_with=()):
    """--sources (v6 SI, learned element spaces of Rignanese, 2026-12-03): named embedding sources restricted to
    the elements they all share. Names: hull_pca15 / global_pca15 (as in the registered sweep), global_pca<d>
    (MatterVial PCA control), icsd_pca<d> (ICSD substitution PCA control), gm_net<d> (learned space, N = 10^5,
    as delivered; distances here are invariant to a common offset, so centring does not change them)."""
    import re
    from xtaldist.embeddings import load_gm_element_space
    out = {}
    for n in dict.fromkeys(list(names) + list(common_with)):  # common_with: sources that only fix the element set
        m = re.fullmatch(r"(hull|global|icsd)_pca(\d+)|gm_net(\d+)", n)
        if m is None:
            raise ValueError(f"unknown source {n}")
        if m.group(3):
            out[n] = load_gm_element_space("net", int(m.group(3)))
        else:
            src = baselines["icsd"] if m.group(1) == "icsd" else static_embeddings[m.group(1)]
            out[n] = _pca_compress_embeddings(src, n_components=int(m.group(2)))
    common = set.intersection(*(set(e) for e in out.values()))
    return {n: {el: v for el, v in out[n].items() if el in common} for n in names}, common


def run_ablation_grid(
    structures, df, static_embeddings, baselines,
    w_chem_values, norms, char_lengths, n_jobs, n_boot, k_values,
    output_dir: Path, boot_sample_frac: float = 1.0,
    checkpoint_csv: Path | None = None, completed_metrics: set[str] | None = None,
    sources: dict | None = None,
):
    """Tier (a): AAMD late_fusion + matrix_fingerprint via cached sweep. With ``sources`` (--sources) only those
    embedding sources are run, each with both late_fusion and matrix_fingerprint."""
    completed_metrics = completed_metrics or set()
    embedding_sources = {}
    for name, emb in static_embeddings.items():
        embedding_sources[name] = emb
    for name, emb in baselines.items():
        embedding_sources[name] = emb

    # Add PCA-15 compressed sources for matrix_fingerprint
    for src_name in ("hull", "global"):
        if src_name in static_embeddings:
            pca15_name = f"{src_name}_pca15"
            pca15_emb = _pca_compress_embeddings(static_embeddings[src_name], n_components=15)
            embedding_sources[pca15_name] = pca15_emb
            logger.info(f"Added PCA-15 compressed source '{pca15_name}' ({len(pca15_emb)} elements, {pca15_emb[sorted(pca15_emb.keys())[0]].shape[0]} dims)")
    if sources is not None:
        embedding_sources = dict(sources)

    logger.info("Building geometry + chemistry caches (Tier 1+2, computed ONCE)...")
    geometry_caches, chem_caches = build_geometry_and_chem_caches(
        structures, embedding_sources, k_amd=K_AMD, n_jobs=n_jobs,
    )

    all_rows = []
    residual_store: dict[str, np.ndarray] = {}

    # Skip late_fusion for PCA-15 sources — those are only needed for matrix_fingerprint
    lf_chem_caches = chem_caches if sources is not None else {k: v for k, v in chem_caches.items() if "pca15" not in k}
    logger.info("Sweeping late_fusion (cheap recombination from cache)...")
    for config, dist_matrix in sweep_late_fusion_matrices(
        geometry_caches, lf_chem_caches, w_chem_values, norms=norms, char_lengths=char_lengths,
    ):
        metric_name = (
            f"xtaldist_{config['embedding_source']}_late_fusion_"
            f"w{config['w_chem']:.2f}_{config['norm']}_{config['char_length']}"
        )
        if metric_name in completed_metrics:
            logger.info(f"[resume] skipping already-completed config {metric_name}")
            del dist_matrix
            continue
        props_filter = CHAR_LENGTH_SWEEP_PROPERTIES if config["char_length"] != "none" else None
        rows, res = evaluate_matrix(metric_name, dist_matrix, df, k_values, n_boot, None, props_filter, boot_sample_frac)
        all_rows.extend(rows)
        if res is not None:
            residual_store[metric_name] = res
        if checkpoint_csv is not None:
            append_rows_to_csv(rows, checkpoint_csv)
        del dist_matrix
        gc.collect()

    logger.info("Sweeping matrix_fingerprint (cheap recombination from cache)...")
    # Only sweep MF for the PCA-15 sources (full-dim sources already completed)
    mf_chem_caches = chem_caches if sources is not None else {k: v for k, v in chem_caches.items() if "pca15" in k}
    for config, dist_matrix in sweep_matrix_fingerprint_matrices(
        geometry_caches, mf_chem_caches, w_chem_values,
    ):
        metric_name = f"xtaldist_{config['embedding_source']}_matrix_fingerprint_w{config['w_chem']:.2f}"
        if metric_name in completed_metrics:
            logger.info(f"[resume] skipping already-completed config {metric_name}")
            del dist_matrix
            continue
        rows, res = evaluate_matrix(metric_name, dist_matrix, df, k_values, n_boot, None, boot_sample_frac=boot_sample_frac)
        all_rows.extend(rows)
        if res is not None:
            residual_store[metric_name] = res
        if checkpoint_csv is not None:
            append_rows_to_csv(rows, checkpoint_csv)
        del dist_matrix
        gc.collect()

    return all_rows, residual_store, geometry_caches


def run_cached_lambda_alpha_grid(
    structures, df, static_embeddings, baselines, fusion_mode,
    w_chem_values, alpha_multipliers, norms, k_buffer, n_jobs, n_boot, k_values,
    boot_sample_frac: float = 1.0, checkpoint_csv: Path | None = None,
    completed_metrics: set[str] | None = None, sources: dict | None = None,
):
    """
    early_fusion / cross_term Tier 3: build ONE geometric candidate buffer
    per structure (independent of lambda/alpha/embedding source/fusion
    mode), then sweep every lambda/alpha value via cheap recombination +
    per-structure correctness verification (see
    jarvis_utils.geometry_cache / jarvis_utils.distance_utils for the
    pruning-bound argument), falling back to an exact recompute only for
    structures where the buffer wasn't provably sufficient.

    cross_term's alpha grid is derived per embedding source from
    ``recommended_alpha_values`` rather than a fixed absolute list, since a
    fixed alpha is only meaningful for O(1)-scale embeddings.
    """
    all_rows = []
    residual_store: dict[str, np.ndarray] = {}
    completed_metrics = completed_metrics or set()
    embedding_sources = dict(sources) if sources is not None else {**static_embeddings, **baselines}

    logger.info(f"Building Tier 3 candidate buffer (k_buffer={k_buffer}) for {fusion_mode}...")
    buffers = build_candidate_buffers(structures, k_buffer, n_jobs=n_jobs)

    if fusion_mode == "cross_term":
        for src_name, emb in embedding_sources.items():
            alpha_values = recommended_alpha_values(emb, multipliers=alpha_multipliers)
            logger.info(f"cross_term alpha grid for '{src_name}' (typical-scale calibrated): "
                        f"{[f'{a:.4g}' for a in alpha_values]}")
            for config, dist_matrix in sweep_cross_term_matrices(
                structures, buffers, {src_name: emb}, alpha_values, k_amd=K_AMD, norms=norms, n_jobs=n_jobs,
            ):
                metric_name = f"xtaldist_{config['embedding_source']}_cross_term_alpha{config['alpha']:.4g}_{config['norm']}"
                if metric_name in completed_metrics:
                    logger.info(f"[resume] skipping already-completed config {metric_name}")
                    del dist_matrix
                    continue
                rows, res = evaluate_matrix(metric_name, dist_matrix, df, k_values, n_boot, None, boot_sample_frac=boot_sample_frac)
                all_rows.extend(rows)
                if res is not None:
                    residual_store[metric_name] = res
                if checkpoint_csv is not None:
                    append_rows_to_csv(rows, checkpoint_csv)
                del dist_matrix
                gc.collect()
    else:  # early_fusion
        for config, dist_matrix in sweep_early_fusion_matrices(
            structures, buffers, embedding_sources, w_chem_values, k_amd=K_AMD, norms=norms, n_jobs=n_jobs,
        ):
            metric_name = f"xtaldist_{config['embedding_source']}_early_fusion_w{config['w_chem']:.2f}_{config['norm']}"
            if metric_name in completed_metrics:
                logger.info(f"[resume] skipping already-completed config {metric_name}")
                del dist_matrix
                continue
            rows, res = evaluate_matrix(metric_name, dist_matrix, df, k_values, n_boot, None, boot_sample_frac=boot_sample_frac)
            all_rows.extend(rows)
            if res is not None:
                residual_store[metric_name] = res
            if checkpoint_csv is not None:
                append_rows_to_csv(rows, checkpoint_csv)
            del dist_matrix
            gc.collect()

    return all_rows, residual_store


def compute_composition_vectors(structures, elem_emb: dict[str, np.ndarray]) -> np.ndarray:
    """
    Tier (a) composition-only descriptor: weighted sum of elemental
    embeddings by stoichiometric fraction, with NO geometric information
    (no neighbour search, no AMD). One vector per structure.

    Uses the reduced composition normalised by total atom count so that
    the descriptor is invariant to cell size (e.g. Fe2O3 and Fe4O6
    produce the same vector).
    """
    from pymatgen.core import Composition
    dim = next(iter(elem_emb.values())).shape[0]
    vecs = np.zeros((len(structures), dim), dtype=np.float64)
    for i, s in enumerate(structures):
        comp = Composition(s.composition.reduced_composition)
        total = sum(comp.values())
        for el, count in comp.items():
            sym = el.symbol
            if sym in elem_emb:
                vecs[i] += (count / total) * elem_emb[sym]
    return vecs


def compute_lattice_only_distance_matrix(structures, k_amd: int = 50) -> np.ndarray:
    """
    Tier (a) lattice-only baseline: AMD of the bare primitive lattice
    (xtaldist.lattice.lattice_amd_primitive), no atomic positions at all.
    Distance is the L-infinity norm between lattice-AMD vectors, matching
    the canonical AMD distance convention (xtaldist.amd.amd_distance).
    """
    from xtaldist.lattice import lattice_amd_primitive

    n = len(structures)
    amds = np.full((n, k_amd), np.nan)
    for i, s in enumerate(structures):
        try:
            species = [str(site.specie.symbol) for site in s]
            amds[i] = lattice_amd_primitive(s.lattice.matrix, s.frac_coords, species, k=k_amd)
        except Exception as e:
            logger.debug(f"lattice_only failed for structure {i}: {e}")

    valid = ~np.isnan(amds).any(axis=1)
    dm = np.full((n, n), np.nan, dtype=np.float32)
    if valid.sum() >= 2:
        vi = np.where(valid)[0]
        dm[np.ix_(vi, vi)] = squareform(pdist(amds[vi], metric="chebyshev")).astype(np.float32)
    return dm


def run_baselines(
    structures, df, args, static_embeddings, n_boot, k_values,
    boot_sample_frac: float = 1.0, checkpoint_csv: Path | None = None,
    completed_metrics: set[str] | None = None,
    completed_props: set[str] | None = None,
):
    rows = []
    residual_store: dict[str, np.ndarray] = {}
    completed_metrics = completed_metrics or set()
    completed_props = completed_props or set()

    def _run(metric_name: str, dm_fn):
        if metric_name in completed_metrics:
            logger.info(f"[resume] skipping already-completed baseline {metric_name}")
            return
        try:
            dm = dm_fn()
        except Exception as e:
            logger.error(f"{metric_name} baseline failed: {e}")
            return
        r, res = evaluate_matrix(metric_name, dm, df, k_values, n_boot, None,
                                  boot_sample_frac=boot_sample_frac,
                                  checkpoint_csv=checkpoint_csv,
                                  completed_props=completed_props)
        rows.extend(r)
        residual_store[metric_name] = res

    if "soap" in args.fusion_modes:
        from xtaldist.baselines.soap import compute_soap_average_features
        def _soap_dm():
            feats = compute_soap_average_features(structures, n_jobs=args.n_jobs)
            feats = np.nan_to_num(feats, nan=0.0)
            return compute_euclidean_distance_matrix(feats)
        _run("soap_average", _soap_dm)

    if "soap_mu1nu1" in args.fusion_modes:
        from xtaldist.baselines.soap import compute_soap_mu1nu1_pca_features
        def _soap_mu1nu1_dm():
            feats = compute_soap_mu1nu1_pca_features(structures, n_jobs=args.n_jobs, pca_dim=832)
            feats = np.nan_to_num(feats, nan=0.0)
            return compute_euclidean_distance_matrix(feats)
        _run("soap_mu1nu1_pca832", _soap_mu1nu1_dm)

    if "soap_mu2_z" in args.fusion_modes:
        from xtaldist.baselines.soap import compute_soap_mu2_z_features
        def _soap_mu2_dm():
            feats = compute_soap_mu2_z_features(structures, n_jobs=args.n_jobs)
            feats = np.nan_to_num(feats, nan=0.0)
            return compute_euclidean_distance_matrix(feats)
        _run("soap_mu2_z", _soap_mu2_dm)

    if "xrd" in args.fusion_modes:
        from xtaldist.baselines.xrd import compute_xrd_distance_matrix
        _run("xrd_pattern", lambda: compute_xrd_distance_matrix(structures))

    if "mattervial_features" in args.fusion_modes:
        mv_cols = [c for c in df.columns if any(x in c for x in ["ROOST_", "MEGNet_", "MVL", "ORB_v3_"])]
        if mv_cols:
            def _mv_dm():
                feats = np.nan_to_num(df[mv_cols].values, nan=0.0)
                return compute_euclidean_distance_matrix(feats)
            _run("mattervial_features", _mv_dm)

    if "gnn_chamfer" in args.fusion_modes:
        if args.gnn_embeddings_path and args.gnn_embeddings_path.exists():
            def _chamfer_dm():
                logger.info(f"Loading precomputed GNN node embeddings from {args.gnn_embeddings_path}")
                with h5py.File(args.gnn_embeddings_path, 'r') as f:
                    valid_mask = f['valid_mask'][:]
                    emb_group = f['embeddings']
                    node_mats = [emb_group[str(i)][:] if valid_mask[i] else None for i in range(len(valid_mask))]
                return compute_chamfer_distance_matrix(node_mats, n_jobs=args.n_jobs)
            _run("gnn_chamfer", _chamfer_dm)
        else:
            logger.warning("gnn_chamfer requested but --gnn-embeddings-path not found; "
                            "run precompute_gnn_embeddings.py restricted to the locked 10K subset first.")

    if "composition_only_global" in args.fusion_modes:
        def _comp_global_dm():
            vecs = compute_composition_vectors(structures, static_embeddings["global"])
            return compute_euclidean_distance_matrix(vecs)
        _run("composition_only_global", _comp_global_dm)

    if "composition_only_hull" in args.fusion_modes:
        def _comp_hull_dm():
            vecs = compute_composition_vectors(structures, static_embeddings["hull"])
            return compute_euclidean_distance_matrix(vecs)
        _run("composition_only_hull", _comp_hull_dm)

    if "composition_only_global_pca15" in args.fusion_modes:
        def _comp_pca_dm():
            pca_emb = _pca_compress_embeddings(static_embeddings["global"], n_components=15)
            vecs = compute_composition_vectors(structures, pca_emb)
            return compute_euclidean_distance_matrix(vecs)
        _run("composition_only_global_pca15", _comp_pca_dm)

    if "composition_only_hull_pca15" in args.fusion_modes:
        def _comp_hull_pca_dm():
            pca_emb = _pca_compress_embeddings(static_embeddings["hull"], n_components=15)
            vecs = compute_composition_vectors(structures, pca_emb)
            return compute_euclidean_distance_matrix(vecs)
        _run("composition_only_hull_pca15", _comp_hull_pca_dm)

    if "composition_only_global_nmf15" in args.fusion_modes:
        def _comp_global_nmf_dm():
            nmf_emb = _nmf_compress_embeddings(static_embeddings["global"], n_components=15)
            vecs = compute_composition_vectors(structures, nmf_emb)
            return compute_euclidean_distance_matrix(vecs)
        _run("composition_only_global_nmf15", _comp_global_nmf_dm)

    if "composition_only_hull_nmf15" in args.fusion_modes:
        def _comp_hull_nmf_dm():
            nmf_emb = _nmf_compress_embeddings(static_embeddings["hull"], n_components=15)
            vecs = compute_composition_vectors(structures, nmf_emb)
            return compute_euclidean_distance_matrix(vecs)
        _run("composition_only_hull_nmf15", _comp_hull_nmf_dm)

    if "lattice_only" in args.fusion_modes:
        _run("lattice_only", lambda: compute_lattice_only_distance_matrix(structures, k_amd=K_AMD))

    if "coulomb_eigen" in args.fusion_modes:
        from xtaldist.baselines.coulomb import compute_coulomb_eigen_features
        def _coulomb_eigen_dm():
            feats = compute_coulomb_eigen_features(structures, n_jobs=args.n_jobs)
            feats = np.nan_to_num(feats, nan=0.0)
            return compute_euclidean_distance_matrix(feats)
        _run("coulomb_eigen", _coulomb_eigen_dm)

    if "coulomb_sorted" in args.fusion_modes:
        from xtaldist.baselines.coulomb import compute_coulomb_sorted_features
        def _coulomb_sorted_dm():
            feats = compute_coulomb_sorted_features(structures, n_jobs=args.n_jobs)
            feats = np.nan_to_num(feats, nan=0.0)
            return compute_euclidean_distance_matrix(feats)
        _run("coulomb_sorted", _coulomb_sorted_dm)

    return rows, residual_store


def main():
    parser = argparse.ArgumentParser(description="E6 locked-10K sweep driver")
    parser.add_argument("--jarvis-structures", type=Path, required=True)
    parser.add_argument("--jarvis-features", type=Path, required=True)
    parser.add_argument("--static-embeddings-dir", type=Path, required=True)
    parser.add_argument("--subsample-dir", type=Path, default=_HERE / "results" / "subsample_10k")
    parser.add_argument("--output-dir", type=Path, default=_HERE / "results" / "subsample_10k")
    parser.add_argument("--fusion-modes", type=str, nargs="+",
                         default=["late_fusion", "matrix_fingerprint", "early_fusion", "cross_term"],
                         choices=["late_fusion", "matrix_fingerprint", "early_fusion", "cross_term",
                                  "soap", "soap_mu1nu1", "soap_mu2_z",
                                  "xrd", "gnn_chamfer", "mattervial_features",
                                  "composition_only_global", "composition_only_hull",
                                  "composition_only_global_pca15", "composition_only_hull_pca15",
                                  "composition_only_global_nmf15", "composition_only_hull_nmf15",
                                  "lattice_only",
                                  "coulomb_eigen", "coulomb_sorted", "composition_only_sources"])
    parser.add_argument("--sources", type=str, nargs="+", default=None,
                         help="run only these embedding sources (see selected_embedding_sources); structures with an "
                              "element outside their common set are excluded and listed in excluded_structures.json")
    parser.add_argument("--common-with", type=str, nargs="+", default=None,
                         help="with --sources: further sources that enter only the common element set")
    parser.add_argument("--gnn-embeddings-path", type=Path, default=None)
    parser.add_argument("--w-chem-values", type=float, nargs="+", default=DEFAULT_W_CHEM_VALUES)
    parser.add_argument("--alpha-multipliers", type=float, nargs="+", default=DEFAULT_ALPHA_MULTIPLIERS,
                         help="Dimensionless multipliers for cross_term's alpha grid; actual alpha per "
                              "embedding source = multiplier / typical_pairwise_embedding_distance "
                              "(see jarvis_utils.geometry_cache.recommended_alpha_values). Replaces a "
                              "fixed absolute alpha grid, which is only meaningful for O(1)-scale embeddings.")
    parser.add_argument("--norms", type=str, nargs="+", default=DEFAULT_NORMS,
                         choices=["linf", "l2", "l1"])
    parser.add_argument("--char-lengths", type=str, nargs="+", default=DEFAULT_CHAR_LENGTHS,
                         choices=["none", "a0", "ellc"])
    parser.add_argument("--k-nn", type=int, nargs="+", default=[5, 10])
    parser.add_argument("--n-boot", type=int, default=DEFAULT_N_BOOT)
    parser.add_argument("--boot-sample-frac", type=float, default=0.3,
                         help="Fraction of the locked subsample used in each bootstrap resample "
                              "(m-out-of-n bootstrap). At 1.0, every resample redoes a full-size "
                              "O(n^2) KNN search, which makes n_boot repeats combinatorially "
                              "infeasible at n=10K; 0.3 cuts per-resample KNN cost by ~10x.")
    parser.add_argument("--k-buffer", type=int, default=K_BUFFER,
                         help="Tier 3 geometric candidate buffer size for early_fusion/cross_term "
                              "(generous multiple of --k-amd; larger = fewer exact-recompute fallbacks)")
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    locked_jids = load_locked_subsample(args.subsample_dir)
    logger.info(f"Locked subsample size: {len(locked_jids)}")

    df, structures = load_jarvis_data(
        args.jarvis_structures, args.jarvis_features, jid_whitelist=locked_jids,
    )
    logger.info(f"Loaded {len(structures)} structures from the locked subsample")

    static_embeddings = load_static_embeddings(args.static_embeddings_dir)
    baselines = load_baselines()
    sources = None
    if args.sources:
        sources, common = selected_embedding_sources(args.sources, static_embeddings, baselines, args.common_with or ())
        keep = [all(el.symbol in common for el in s.composition.elements) for s in structures]
        excluded = df.loc[[not k for k in keep], "jid"].tolist() if "jid" in df.columns else [i for i, k in enumerate(keep) if not k]
        structures = [s for s, k in zip(structures, keep) if k]
        df = df[keep].reset_index(drop=True)
        (args.output_dir / "excluded_structures.json").write_text(json.dumps(
            {"sources": args.sources, "n_common_elements": len(common), "n_kept": len(structures),
             "n_excluded": len(excluded), "excluded": excluded}, indent=1))
        logger.info(f"--sources {args.sources}: {len(common)} common elements, {len(structures)} structures kept, "
                    f"{len(excluded)} excluded")

    summary_path = args.output_dir / "summary_metrics_10k.csv"
    completed_metrics = load_completed_metrics(summary_path)
    completed_props = load_completed_props(summary_path)
    if completed_metrics:
        logger.info(f"[resume] found {len(completed_metrics)} already-completed configs in "
                    f"{summary_path}; these will be skipped.")
    if completed_props:
        logger.info(f"[resume] found {len(completed_props)} already-completed property-level results")

    all_rows = []
    residual_store: dict[str, np.ndarray] = {}

    if any(m in args.fusion_modes for m in ("late_fusion", "matrix_fingerprint")):
        rows, res, _ = run_ablation_grid(
            structures, df, static_embeddings, baselines,
            args.w_chem_values, args.norms, args.char_lengths,
            args.n_jobs, args.n_boot, args.k_nn, args.output_dir,
            boot_sample_frac=args.boot_sample_frac,
            checkpoint_csv=summary_path, completed_metrics=completed_metrics, sources=sources,
        )
        all_rows.extend(rows)
        residual_store.update(res)

    for fm in ("early_fusion", "cross_term"):
        if fm in args.fusion_modes:
            rows, res = run_cached_lambda_alpha_grid(
                structures, df, static_embeddings, baselines, fm,
                args.w_chem_values, args.alpha_multipliers, args.norms, args.k_buffer,
                args.n_jobs, args.n_boot, args.k_nn,
                boot_sample_frac=args.boot_sample_frac,
                checkpoint_csv=summary_path, completed_metrics=completed_metrics, sources=sources,
            )
            all_rows.extend(rows)
            residual_store.update(res)

    if sources is not None and "composition_only_sources" in args.fusion_modes:
        for name, emb in sources.items():
            metric_name = f"composition_only_{name}"
            if metric_name in completed_metrics:
                continue
            dm = compute_euclidean_distance_matrix(compute_composition_vectors(structures, emb))
            rows, res = evaluate_matrix(metric_name, dm, df, args.k_nn, args.n_boot, None,
                                        boot_sample_frac=args.boot_sample_frac, checkpoint_csv=summary_path)
            all_rows.extend(rows)
            residual_store[metric_name] = res

    rows, res = run_baselines(
        structures, df, args, static_embeddings, args.n_boot, args.k_nn,
        boot_sample_frac=args.boot_sample_frac,
        checkpoint_csv=summary_path, completed_metrics=completed_metrics,
        completed_props=completed_props,
    )
    all_rows.extend(rows)
    residual_store.update(res)

    logger.info(f"Wrote {len(all_rows)} new summary rows (incrementally, config-by-config) to {summary_path}")

    # Paired Wilcoxon: every AAMD (late_fusion default norm/char_length) config
    # vs every Tier (b) baseline, on the k=10 per-structure residuals.
    # NOTE: on a resumed run, residual_store only holds configs computed in
    # THIS invocation (skipped/already-completed configs don't repopulate
    # their residual arrays), so Wilcoxon coverage may be partial after a
    # resume. The dedicated winner-vs-baselines follow-up job recomputes
    # residuals for everything it needs, so this is not a correctness issue.
    wilcoxon_rows = []
    baseline_names = [n for n in residual_store if n in (
        "soap_average", "soap_mu1nu1_pca832", "soap_mu2_z",
        "xrd_pattern", "gnn_chamfer", "mattervial_features",
        "composition_only_global", "composition_only_hull", "composition_only_global_pca15",
        "lattice_only",
    )]
    aamd_names = [n for n in residual_store if n not in baseline_names]
    for aamd_name in aamd_names:
        for base_name in baseline_names:
            stat, p = paired_wilcoxon(residual_store[aamd_name], residual_store[base_name])
            wilcoxon_rows.append({"method_a": aamd_name, "method_b": base_name, "statistic": stat, "p_value": p})

    if wilcoxon_rows:
        wilcoxon_df = pd.DataFrame(wilcoxon_rows)
        wilcoxon_path = args.output_dir / "wilcoxon_pairs.csv"
        wilcoxon_df.to_csv(wilcoxon_path, index=False)
        logger.info(f"Wrote {len(wilcoxon_df)} Wilcoxon comparisons to {wilcoxon_path}")

    logger.info("E6 10K sweep complete.")


if __name__ == "__main__":
    main()

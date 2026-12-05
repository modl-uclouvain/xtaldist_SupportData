#!/usr/bin/env python3
"""
JARVIS Embeddings Evaluation
============================
Evaluate local consistency of different embedding distance metrics on JARVIS DFT 3D dataset.

Computes for each of 29 properties and each distance metric:
- UMAP visualization colored by property
- KNN regression error (local predictability)
- Average neighborhood variance (local spread)
- Moran's I (spatial autocorrelation)
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
from pathlib import Path
from typing import Any
from scipy.sparse import csr_matrix

import numpy as np
import pandas as pd
import h5py
from pymatgen.core import Structure

_HERE = Path(__file__).parent
_XTALDIST_ROOT = _HERE.parent.parent  # Go up to XTALDIST root
_XTALDIST_SRC = _XTALDIST_ROOT / "src"
sys.path.insert(0, str(_XTALDIST_SRC))
sys.path.insert(0, str(_HERE))

from xtaldist.evaluation.distance_utils import (
    compute_chamfer_distance_matrix,
    compute_euclidean_distance_matrix,
    compute_xtaldist_distance_matrix,
    compute_xtaldist_dynamic_distance_matrix,
)
from xtaldist.evaluation.local_metrics import (
    knn_regression_error,
    morans_i,
    neighborhood_variance,
    hubness_skewness,
    global_monotonicity,
    cluster_purity,
    _spg_to_crystal_system,
)
from xtaldist.evaluation.umap_utils import compute_umap, plot_umap_colored

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ── Configuration ─────────────────────────────────────────────────────────────

# 29 JARVIS DFT 3D properties
JARVIS_PROPERTIES = [
    'p-powerfact', 'formation_energy_peratom', 'optb88vdw_bandgap', 'optb88vdw_total_energy',
    'ehull', 'mbj_bandgap', 'bulk_modulus_kv', 'shear_modulus_gv', 'magmom_oszicar',
    'slme', 'spillage', 'kpoint_length_unit', 'encut', 'epsx', 'epsy', 'epsz',
    'mepsx', 'mepsy', 'mepsz', 'dfpt_piezo_max_dielectric', 'dfpt_piezo_max_dij',
    'dfpt_piezo_max_eij', 'exfoliation_energy', 'max_efg', 'avg_elec_mass',
    'avg_hole_mass', 'n-Seebeck', 'n-powerfact', 'p-Seebeck',
]

DEFAULT_W_CHEM_VALUES = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
DEFAULT_ALPHA_VALUES = [0.1, 0.5, 1.0, 2.0, 5.0]  # Alpha sweep for cross_term mode
DEFAULT_K_VALUES = [2, 3, 5, 8, 10, 20, 30]  # Default k-sweep values
DEFAULT_N_TEST = 1000
K_AMD = 50

# ── Data Loading ─────────────────────────────────────────────────────────────

def load_static_embeddings(
    embeddings_dir: Path,
) -> dict[str, dict[str, np.ndarray]]:
    """
    Load static embeddings from H5 files.
    
    The H5 structure is: f['elements'][element_symbol] = 832-dim concatenated vector.
    Uses the pipeline's load_embeddings_h5 to read correctly.
    
    Returns:
        Dictionary with keys 'hull' and 'global', each containing {element: 832-dim vector}
    """
    from utils.embedding_utils import load_embeddings_h5

    embeddings = {}
    
    for name, fname in [("hull", "hull_mean_embeddings.h5"), ("global", "global_mean_embeddings.h5")]:
        path = embeddings_dir / fname
        if path.exists():
            emb = load_embeddings_h5(path)
            embeddings[name] = emb
            logger.info(f"Loaded {name} embeddings: {len(emb)} elements")
        else:
            logger.warning(f"{name.capitalize()} embeddings not found at {path}")
    
    return embeddings


def load_baselines() -> dict[str, dict[str, np.ndarray]]:
    """Load Pettifor and ICSD substitution baselines from xtaldist."""
    try:
        from xtaldist.embeddings import _pettifor, _substitution
    except ImportError as e:
        logger.error(f"Failed to import xtaldist baselines: {e}")
        return {}
    
    baselines = {}
    
    # Pettifor
    petti_raw = _pettifor()
    baselines["pettifor"] = petti_raw
    logger.info(f"Loaded Pettifor baseline ({len(petti_raw)} elements)")
    
    # ICSD substitution
    sub_raw = _substitution()
    baselines["icsd"] = sub_raw
    logger.info(f"Loaded ICSD substitution baseline ({len(sub_raw)} elements)")
    
    return baselines


def load_jarvis_data(
    structures_path: Path,
    features_path: Path,
    test_mode: bool = False,
    n_test: int = 1000,
    jid_whitelist: set[str] | None = None,
) -> tuple[pd.DataFrame, list[Structure]]:
    """
    Load and merge JARVIS structures and features data.
    Reads features CSV lazily in chunks to avoid loading 3.7GB all at once.
    
    Args:
        structures_path: Path to jarvis_dft_3d_with_structures.csv
        features_path: Path to jarvis_dft_3d_mattervial_features.csv
        test_mode: If True, sample n_test structures
        n_test: Number of samples for test mode
        jid_whitelist: If provided, restrict to these jids only (e.g. the
            locked E6 10K subsample) BEFORE parsing structures/features, so
            the full 76K set is never fully materialised. Takes precedence
            over test_mode.
        
    Returns:
        Tuple of (DataFrame with properties, list of pymatgen Structures)
    """
    logger.info(f"Loading JARVIS structures from {structures_path}")
    df_structures = pd.read_csv(structures_path, low_memory=False)
    logger.info(f"Loaded {len(df_structures)} structures")

    if jid_whitelist is not None:
        df_structures = df_structures[df_structures["jid"].isin(jid_whitelist)]
        df_structures = df_structures.reset_index(drop=True)
        logger.info(f"Restricted to locked jid whitelist: {len(df_structures)}/{len(jid_whitelist)} found")
    # Sample BEFORE reading the large features file
    elif test_mode:
        df_structures = df_structures.sample(n=min(n_test, len(df_structures)), random_state=42)
        df_structures = df_structures.reset_index(drop=True)
        logger.info(f"Test mode: sampled {len(df_structures)} structures")
    
    needed_jids = set(df_structures["jid"].tolist())
    logger.info(f"Reading features for {len(needed_jids)} jids (chunked)...")
    
    # Detect ID column in features CSV (first chunk peek)
    feat_id_col = None
    for peek in pd.read_csv(features_path, chunksize=5):
        for candidate in ("jid", "material_id", "id"):
            if candidate in peek.columns:
                feat_id_col = candidate
                break
        break
    if feat_id_col is None:
        logger.error("Cannot find ID column (jid/material_id/id) in features CSV")
        feat_id_col = "material_id"
    logger.info(f"Features CSV ID column: {feat_id_col}")
    
    chunks = []
    chunk_size = 500
    for chunk in pd.read_csv(features_path, chunksize=chunk_size):
        sub = chunk[chunk[feat_id_col].isin(needed_jids)]
        if len(sub) > 0:
            chunks.append(sub)
        if sum(len(c) for c in chunks) >= len(needed_jids):
            break
    
    if chunks:
        df_features = pd.concat(chunks, ignore_index=True)
        df_features = df_features.drop_duplicates(subset=feat_id_col)
        # Normalize to "jid" for merging
        if feat_id_col != "jid":
            df_features = df_features.rename(columns={feat_id_col: "jid"})
        logger.info(f"Loaded features for {len(df_features)} entries")
    else:
        logger.warning("No feature rows matched; proceeding without MatterVial features")
        df_features = pd.DataFrame({"jid": list(needed_jids)})
    
    # Merge on jid
    df = df_structures.merge(df_features, on="jid", how="inner", suffixes=("", "_mv"))
    df = df.reset_index(drop=True)
    logger.info(f"Merged to {len(df)} structures with features")
    
    # Parse structures from JSON
    structures = []
    valid_rows = []
    for idx in range(len(df)):
        row = df.iloc[idx]
        try:
            struct = Structure.from_dict(json.loads(row["structure"]))
            structures.append(struct)
            valid_rows.append(idx)
        except Exception as e:
            logger.warning(f"Failed to parse structure for {row['jid']}: {e}")
    
    df = df.iloc[valid_rows].reset_index(drop=True)
    logger.info(f"Final dataset: {len(df)} valid structures")
    
    return df, structures


def _norm_slice_for_models(
    live_models: list[str],
    norm_params: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (mu, sigma) slices for the given subset of live models."""
    try:
        from phase5_dynamic_embeddings import MODELS, _MODEL_DIMS
    except ImportError:
        return np.zeros(1), np.ones(1)
    
    mu_full    = np.array(norm_params["mean"], dtype=np.float64)
    sigma_full = np.array(norm_params["std"],  dtype=np.float64)
    live_set   = set(live_models)
    indices: list[int] = []
    offset = 0
    for m in MODELS:
        dim = _MODEL_DIMS.get(m, 0)
        if m in live_set:
            indices.extend(range(offset, offset + dim))
        offset += dim
    idx = np.array(indices, dtype=int)
    if len(idx) == 0:
        return mu_full, sigma_full
    return mu_full[idx], sigma_full[idx]


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="JARVIS Embeddings Evaluation")
    parser.add_argument("--jarvis-structures", type=Path, required=True,
                        help="Path to jarvis_dft_3d_with_structures.csv")
    parser.add_argument("--jarvis-features", type=Path, required=True,
                        help="Path to jarvis_dft_3d_mattervial_features.csv")
    parser.add_argument("--static-embeddings-dir", type=Path, required=True,
                        help="Path to elemental_embeddings directory (hull, global)")
    parser.add_argument("--output-dir", type=Path, default=_HERE / "results",
                        help="Output directory for results")
    parser.add_argument("--no-gnn", action="store_true",
                        help="Disable live GNN Chamfer distance (enabled by default)")
    parser.add_argument("--gnn-embeddings-path", type=Path, default=None,
                        help="Path to precomputed GNN embeddings HDF5 file (skips live inference)")
    parser.add_argument("--live-models", type=str, default=None,
                        help="Comma-separated ML39 model names (default: all non-ORB live models)")
    parser.add_argument("--fusion-mode", type=str, default="early_fusion",
                        choices=["early_fusion", "late_fusion", "cross_term", "matrix_fingerprint", "gnn_chamfer", "mattervial_features"],
                        help="Fusion mode or baseline metric to run")
    parser.add_argument("--alpha", type=float, default=1.0,
                        help="Alpha parameter for cross_term fusion mode (default: 1.0)")
    parser.add_argument("--alpha-values", type=float, nargs="+", default=DEFAULT_ALPHA_VALUES,
                        help="Alpha values for cross_term sweep (default: 0.1 0.5 1.0 2.0 5.0)")
    parser.add_argument("--matrix-distance", type=str, default="frobenius",
                        choices=["frobenius"],
                        help="Distance metric for matrix_fingerprint mode (only frobenius supported)")
    parser.add_argument("--test", action="store_true",
                        help="Run on small subset for testing")
    parser.add_argument("--n-test", type=int, default=DEFAULT_N_TEST,
                        help="Number of samples for --test mode")
    parser.add_argument("--k-nn", type=int, nargs="+", default=DEFAULT_K_VALUES,
                        help="K values for KNN metrics (single value or list for sweep)")
    parser.add_argument("--w-chem-values", type=float, nargs="+", default=DEFAULT_W_CHEM_VALUES,
                        help="w_chem values for xtaldist sweep")
    parser.add_argument("--n-jobs", type=int, default=-1,
                        help="Number of parallel jobs for distance computation (-1 = all cores)")

    args = parser.parse_args()
    
    # Normalize k-nn to list
    if isinstance(args.k_nn, int):
        k_values = [args.k_nn]
    else:
        k_values = list(args.k_nn)
    
    # Use k=10 as default for UMAP and non-sweep metrics
    default_k = 10
    
    logger.info("Starting JARVIS embeddings evaluation...")
    logger.info(f"Test mode: {args.test} (n={args.n_test if args.test else 'full dataset'})")
    logger.info(f"K values for sweep: {k_values}")
    logger.info(f"Default k for UMAP and global metrics: {default_k}")
    logger.info(f"w_chem values: {args.w_chem_values}")
    
    # Create output directories
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for fusion in ["early_fusion", "late_fusion", "cross_term", "matrix_fingerprint", "gnn_chamfer", "mattervial_features"]:
        (args.output_dir / "distance_matrices" / fusion).mkdir(parents=True, exist_ok=True)
        (args.output_dir / "umap_plots" / fusion).mkdir(parents=True, exist_ok=True)
        (args.output_dir / "metrics" / fusion).mkdir(parents=True, exist_ok=True)

    # Load data
    df, structures = load_jarvis_data(
        args.jarvis_structures,
        args.jarvis_features,
        test_mode=args.test,
        n_test=args.n_test,
    )
    
    # Load spg_number and map to crystal systems
    if "spg_number" in df.columns:
        spg_numbers = df["spg_number"].values
        # Use pd.isna() instead of np.isnan() to safely handle mixed string/float NaN types from pandas
        crystal_systems = np.array([_spg_to_crystal_system(s) if not pd.isna(s) else np.nan for s in spg_numbers])
        # Map crystal systems to integers for cluster_purity
        unique_systems = ["triclinic", "monoclinic", "orthorhombic", "tetragonal", "trigonal", "hexagonal", "cubic"]
        system_to_id = {sys: idx for idx, sys in enumerate(unique_systems)}
        # Dictionary .get() automatically handles NaNs and "unknowns" by returning the default np.nan
        crystal_system_ids = np.array([system_to_id.get(sys, np.nan) for sys in crystal_systems])
        logger.info(f"Loaded spg_number: {len(spg_numbers)} entries, mapped to crystal systems")
    else:
        logger.warning("spg_number not found in dataframe, cluster purity will be skipped")
        crystal_system_ids = None
    
    # Load static embeddings and baselines
    static_embeddings = load_static_embeddings(args.static_embeddings_dir)
    baselines = load_baselines()

    # Helper function to compute, save, and delete from RAM
    def compute_and_save(metric_name: str, compute_func, *func_args, **kwargs) -> None:
        """Compute distance matrix, save to disk, and delete from RAM."""
        # Determine fusion mode for subdirectory
        fusion_mode = None
        if "early_fusion" in metric_name:
            fusion_mode = "early_fusion"
        elif "late_fusion" in metric_name:
            fusion_mode = "late_fusion"
        elif "cross_term" in metric_name:
            fusion_mode = "cross_term"
        elif "matrix_fingerprint" in metric_name:
            fusion_mode = "matrix_fingerprint"
        elif metric_name == "gnn_chamfer":
            fusion_mode = "gnn_chamfer"
        elif metric_name == "mattervial_features":
            fusion_mode = "mattervial_features"

        # Set output path
        if fusion_mode:
            out_path = args.output_dir / "distance_matrices" / fusion_mode / f"{metric_name}.h5"
        else:
            out_path = args.output_dir / "distance_matrices" / f"{metric_name}.h5"

        if out_path.exists():
            is_completed = False
            try:
                with h5py.File(out_path, 'r') as f:
                    if f.attrs.get("completed", False):
                        is_completed = True
            except Exception:
                pass # File is corrupted or unreadable

            if is_completed:
                logger.info(f"Skipping {metric_name}, already completed on disk.")
                return
            else:
                logger.info(f"Found incomplete {metric_name} on disk. Resuming...")

        logger.info(f"Computing {metric_name}...")
        
        # Pass output_path to all distance functions for direct HDF5 writing
        dm = compute_func(*func_args, output_path=str(out_path), **kwargs)
        
        # If dm is not None, save to HDF5 (for functions that don't support output_path)
        if dm is not None:
            with h5py.File(out_path, 'w') as f:
                f.create_dataset('distance_matrix', data=dm, compression='gzip', compression_opts=4)
                f.attrs['completed'] = True
            # Nuke from RAM
            del dm
            gc.collect()

    # GENERATION PHASE: Compute, Save to Disk, Delete from RAM
    logger.info("GENERATION PHASE: Computing and saving distance matrices...")
    completed_metrics = []
    
    xtaldist_modes = ["early_fusion", "late_fusion", "cross_term", "matrix_fingerprint"]

    # 1. MatterVial Features Baseline
    if args.fusion_mode == "mattervial_features":
        mv_feature_cols = [c for c in df.columns if any(x in c for x in ["ROOST_", "MEGNet_", "MVL", "ORB_v3_"])]
        if mv_feature_cols:
            logger.info(f"Found {len(mv_feature_cols)} MatterVial feature columns")
            mv_features = df[mv_feature_cols].values
            mv_features = np.nan_to_num(mv_features, nan=0.0)
            compute_and_save("mattervial_features", compute_euclidean_distance_matrix, mv_features)
            completed_metrics.append("mattervial_features")
        else:
            logger.warning("No MatterVial feature columns found")

    # 2. Static xtaldist sweeps
    if args.fusion_mode in xtaldist_modes:
        # cross_term: sweep alpha values directly; other modes: sweep w_chem
        is_cross_term = (args.fusion_mode == "cross_term")
        emb_sources = []
        if "hull" in static_embeddings:
            emb_sources.append(("hull", static_embeddings["hull"]))
        if "global" in static_embeddings:
            emb_sources.append(("global", static_embeddings["global"]))
        if "pettifor" in baselines:
            emb_sources.append(("pettifor", baselines["pettifor"]))
        if "icsd" in baselines:
            emb_sources.append(("icsd", baselines["icsd"]))

        for src_name, src_emb in emb_sources:
            if is_cross_term:
                for a in args.alpha_values:
                    metric_name = f"xtaldist_{src_name}_cross_term_alpha{a:.1f}"
                    compute_and_save(
                        metric_name, compute_xtaldist_distance_matrix,
                        structures, src_emb, 1.0, k_amd=K_AMD,
                        fusion_mode="cross_term", alpha=a, matrix_distance=args.matrix_distance,
                        n_jobs=args.n_jobs
                    )
                    completed_metrics.append(metric_name)
            else:
                for w in args.w_chem_values:
                    metric_name = f"xtaldist_{src_name}_{args.fusion_mode}_w{w:.2f}"
                    compute_and_save(
                        metric_name, compute_xtaldist_distance_matrix,
                        structures, src_emb, w, k_amd=K_AMD,
                        fusion_mode=args.fusion_mode, alpha=args.alpha, matrix_distance=args.matrix_distance,
                        n_jobs=args.n_jobs
                    )
                    completed_metrics.append(metric_name)

    # 3. Dynamic GNN Embeddings Block (Chamfer & Dynamic xtaldist)
    if not args.no_gnn and (args.fusion_mode in xtaldist_modes or args.fusion_mode == "gnn_chamfer"):
        node_mats_raw = None
        
        # Try to load precomputed embeddings if path provided
        if args.gnn_embeddings_path:
            logger.info(f"Loading precomputed GNN embeddings from {args.gnn_embeddings_path}")
            try:
                import json
                # Load metadata JSON (try both naming conventions)
                metadata_path = args.gnn_embeddings_path.with_suffix('.json')
                if not metadata_path.exists():
                    stem = args.gnn_embeddings_path.stem
                    if stem.startswith("gnn_embeddings_"):
                        stem = stem.replace("gnn_embeddings_", "")
                    metadata_path = args.gnn_embeddings_path.parent / f"metadata_{stem}.json"
                if not metadata_path.exists():
                    raise FileNotFoundError(f"Metadata file not found: tried {args.gnn_embeddings_path.with_suffix('.json')} and {metadata_path}")

                with open(metadata_path) as f:
                    metadata = json.load(f)

                # Determine requested model set
                try:
                    from phase5_dynamic_embeddings import LIVE_MODELS_DEFAULT, MODELS
                    requested_models = args.live_models.split(",") if args.live_models else LIVE_MODELS_DEFAULT
                except ImportError:
                    requested_models = args.live_models.split(",") if args.live_models else []

                saved_models = set(metadata['models'])
                requested_set = set(requested_models)

                if len(saved_models) == 11 and saved_models == set(MODELS):
                    logger.info(f"Using full 832-dim embeddings (all models), skipping model set validation")
                elif requested_set != saved_models:
                    raise ValueError(
                        f"Model set mismatch: requested {requested_set}, "
                        f"saved embeddings have {saved_models}. "
                        f"Recompute with correct --live-models flag."
                    )
                else:
                    logger.info(f"Model set verified: {requested_models}")
                
                # Load embeddings from HDF5
                with h5py.File(args.gnn_embeddings_path, 'r') as f:
                    valid_mask = f['valid_mask'][:]
                    emb_group = f['embeddings']
                    node_mats_raw = []
                    for i in range(len(valid_mask)):
                        if valid_mask[i]:
                            node_mats_raw.append(emb_group[str(i)][:])
                        else:
                            node_mats_raw.append(None)
                
                logger.info(f"Loaded {sum(valid_mask)}/{len(node_mats_raw)} valid embeddings")
                
            except Exception as e:
                logger.error(f"Failed to load precomputed embeddings: {e}")
                logger.warning("Falling back to live inference")
                args.gnn_embeddings_path = None
        
        # Run live inference if no precomputed embeddings available
        if not args.gnn_embeddings_path:
            logger.info(f"Computing GNN embeddings with models: {args.live_models}")
            try:
                from phase5_dynamic_embeddings import extract_dynamic_embeddings_live, LIVE_MODELS_DEFAULT
                from utils.embedding_utils import load_normalization_params
            except ImportError as e:
                logger.error(f"Failed to import live inference functions: {e}")
                logger.warning("Skipping dynamic embeddings block")
            else:
                live_models = args.live_models.split(",") if args.live_models else LIVE_MODELS_DEFAULT
                logger.info(f"Using live models: {live_models}")

                # Load normalization params if available
                norm_params_path = args.static_embeddings_dir / "normalization_params.json"
                norm_params = None
                if norm_params_path.exists():
                    norm_params = load_normalization_params(norm_params_path)
                    logger.info("Loaded normalization parameters")

                # Run live MatterVial inference IN BATCHES
                batch_size = 2000
                node_mats_raw = []
                logger.info(f"Extracting live embeddings in batches of {batch_size}...")
                
                for i in range(0, len(structures), batch_size):
                    batch_structs = structures[i:i + batch_size]
                    logger.info(f"  GNN Inference: rows {i} to {min(i + batch_size, len(structures))} / {len(structures)}")
                    
                    batch_mats = extract_dynamic_embeddings_live(batch_structs, live_models)
                    node_mats_raw.extend(batch_mats)
                    
                    del batch_structs, batch_mats
                    gc.collect()

                # Apply Z-normalization if available
                if norm_params is not None:
                    try:
                        mu_live, sigma_live = _norm_slice_for_models(live_models, norm_params)
                        normed = []
                        for nm in node_mats_raw:
                            if nm is None:
                                normed.append(None)
                                continue
                            try:
                                normed.append((nm - mu_live) / sigma_live)
                            except Exception:
                                normed.append(nm)
                        node_mats_raw = normed
                        logger.info("Applied Z-normalization to node embeddings")
                    except Exception as e:
                        logger.warning(f"Normalization failed: {e}")

        # Distribute the GNN embeddings to the requested computation
        if node_mats_raw is not None:
            # ONLY run Chamfer if explicitly requested
            if args.fusion_mode == "gnn_chamfer":
                compute_and_save("gnn_chamfer", compute_chamfer_distance_matrix, node_mats_raw, n_jobs=args.n_jobs)
                completed_metrics.append("gnn_chamfer")
                logger.info("GNN Chamfer distance matrix computed")

            # ONLY run dynamic xtaldist if an xtaldist mode is requested
            elif args.fusion_mode in xtaldist_modes:
                if args.fusion_mode == "cross_term":
                    for a in args.alpha_values:
                        metric_name = f"xtaldist_dynamic_cross_term_alpha{a:.1f}"
                        compute_and_save(
                            metric_name, compute_xtaldist_dynamic_distance_matrix,
                            structures, node_mats_raw, 1.0, k_amd=K_AMD,
                            fusion_mode="cross_term", alpha=a, matrix_distance=args.matrix_distance,
                            n_jobs=args.n_jobs
                        )
                        completed_metrics.append(metric_name)
                else:
                    for w in args.w_chem_values:
                        metric_name = f"xtaldist_dynamic_{args.fusion_mode}_w{w:.2f}"
                        compute_and_save(
                            metric_name, compute_xtaldist_dynamic_distance_matrix,
                            structures, node_mats_raw, w, k_amd=K_AMD,
                            fusion_mode=args.fusion_mode, alpha=args.alpha, matrix_distance=args.matrix_distance,
                            n_jobs=args.n_jobs
                        )
                        completed_metrics.append(metric_name)
                logger.info("Dynamic GNN xtaldist sweep complete")

    logger.info(f"GENERATION PHASE complete: {len(completed_metrics)} distance matrices saved to disk")

    # EVALUATION PHASE: Load one metric, evaluate all properties, clear RAM
    logger.info("EVALUATION PHASE: Loading metrics one at a time...")
    
    # Load existing metrics CSV if it exists for checkpointing
    metrics_csv_path = args.output_dir / "metrics" / f"summary_metrics_{args.fusion_mode}.csv"
    completed_metric_keys = set()
    if metrics_csv_path.exists():
        try:
            existing_df = pd.read_csv(metrics_csv_path)
            completed_metric_keys = set(f"{row['metric']}_{row['property']}" for _, row in existing_df.iterrows())
            logger.info(f"Loaded {len(completed_metric_keys)} completed metric-property combinations from CSV")
        except Exception as e:
            logger.warning(f"Failed to load existing metrics CSV: {e}")
    
    all_metrics = []

    # Loop over METRICS first, not properties
    for metric_name in completed_metrics:
        logger.info(f"--- Evaluating Metric: {metric_name} ---")

        # Determine fusion mode for loading
        fusion_mode = None
        if "early_fusion" in metric_name:
            fusion_mode = "early_fusion"
        elif "late_fusion" in metric_name:
            fusion_mode = "late_fusion"
        elif "cross_term" in metric_name:
            fusion_mode = "cross_term"
        elif "matrix_fingerprint" in metric_name:
            fusion_mode = "matrix_fingerprint"
        elif metric_name == "gnn_chamfer":
            fusion_mode = "gnn_chamfer"
        elif metric_name == "mattervial_features":
            fusion_mode = "mattervial_features"

        # Check if all PNGs for this metric already exist
        if fusion_mode:
            metric_plot_dir = args.output_dir / "umap_plots" / fusion_mode
        else:
            metric_plot_dir = args.output_dir / "umap_plots"
        
        # Count how many properties have valid PNGs
        expected_pngs = 0
        existing_pngs = 0
        for prop in JARVIS_PROPERTIES:
            if prop in df.columns:
                expected_pngs += 1
                prop_dir = metric_plot_dir / prop
                if (prop_dir / f"{metric_name}.png").exists():
                    existing_pngs += 1
        
        skip_umap = (expected_pngs > 0 and existing_pngs == expected_pngs)
        if skip_umap:
            logger.info(f"Skipping UMAP for {metric_name}: all {expected_pngs} PNGs already exist")

        # Load single matrix into RAM
        if fusion_mode:
            dm_path = args.output_dir / "distance_matrices" / fusion_mode / f"{metric_name}.h5"
        else:
            dm_path = args.output_dir / "distance_matrices" / f"{metric_name}.h5"
        
        # ---------------------------------------------------------
        # THE FIX: SCRUB ALL NaNs INCREMENTALLY TO PREVENT MEMORY SPIKE
        # ---------------------------------------------------------
        # Calculate NaN mask by reading chunks (uses negligible RAM)
        with h5py.File(dm_path, 'r') as f:
            dset = f['distance_matrix']
            n_rows = dset.shape[0]
            
            # 1. Calculate mask by reading chunks
            valid_struct_mask = np.ones(n_rows, dtype=bool)
            chunk_size = 5000
            for i in range(0, n_rows, chunk_size):
                end_i = min(i + chunk_size, n_rows)
                chunk = dset[i:end_i, :]
                valid_struct_mask[i:end_i] = ~np.isnan(chunk).any(axis=1)
                del chunk
            
            n_valid = valid_struct_mask.sum()
            
            if n_valid < max(k_values) + 2:
                logger.warning(f"Metric {metric_name} has too few valid structures ({n_valid}). Skipping.")
                gc.collect()
                continue
            
            # 2. Load full matrix from HDF5 at once (much faster than row-by-row)
            logger.info(f"Loading {n_valid} valid structures from {metric_name}...")
            valid_indices = np.where(valid_struct_mask)[0]
            full_matrix = dset[:]
            clean_dist_matrix = full_matrix[np.ix_(valid_indices, valid_indices)].astype(np.float32)
            del full_matrix
        # ---------------------------------------------------------

        # A. Compute UMAP ONCE for this metric (at default k=10)
        embedding = None
        if not skip_umap:
            logger.info(f"Computing UMAP for {n_valid} valid structures...")
            try:
                embedding, _ = compute_umap(clean_dist_matrix)
            except Exception as e:
                logger.warning(f"UMAP failed for {metric_name}: {e}")
                embedding = None
        
        # B. Compute global metrics once per metric (at k=10)
        # Hubness skewness
        hubness = hubness_skewness(clean_dist_matrix, k=default_k)
        
        # Cluster purity (if spg_number available)
        if crystal_system_ids is not None:
            clean_crystal_ids = crystal_system_ids[valid_struct_mask]
            # Filter to valid crystal systems
            crystal_valid_mask = ~np.isnan(clean_crystal_ids)
            if crystal_valid_mask.sum() >= default_k + 2:
                purity = cluster_purity(clean_dist_matrix[np.ix_(crystal_valid_mask, crystal_valid_mask)], 
                                        clean_crystal_ids[crystal_valid_mask], k=default_k)
            else:
                purity = np.nan
        else:
            purity = np.nan

        # C. Loop over properties to calculate metrics and plot
        for prop in JARVIS_PROPERTIES:
            if prop not in df.columns:
                continue
            
            # Skip if this metric-property combination already exists in CSV
            metric_key = f"{metric_name}_{prop}"
            if metric_key in completed_metric_keys:
                logger.info(f"Skipping {metric_name}_{prop}: already in CSV")
                continue

            # Load properties and slice them using the SAME mask so they align perfectly with the matrix
            raw_property_values = pd.to_numeric(df[prop], errors="coerce").values.astype(float)
            clean_property_values = raw_property_values[valid_struct_mask]

            # Some structures might have valid distances but missing property values (NaNs in JARVIS)
            # We must do a SECOND scrub for missing property labels
            prop_valid_mask = ~np.isnan(clean_property_values)
            if prop_valid_mask.sum() < max(k_values) + 2:
                continue

            valid_idx = np.where(prop_valid_mask)[0]
            final_dist_matrix = clean_dist_matrix[np.ix_(valid_idx, valid_idx)]
            final_property_values = clean_property_values[prop_valid_mask]

            # Create property-specific output directory
            if fusion_mode:
                prop_dir = args.output_dir / "umap_plots" / fusion_mode / prop
                prop_dir.mkdir(parents=True, exist_ok=True)
            else:
                prop_dir = args.output_dir / "umap_plots" / prop
                prop_dir.mkdir(parents=True, exist_ok=True)

            prop_metrics = {
                "property": prop, 
                "metric": metric_name, 
                "n_samples": int(prop_valid_mask.sum()),
                "hubness_skewness": hubness,
                "cluster_purity": purity
            }

            # Calculate KNN regression error and neighborhood variance for each k
            for k in k_values:
                if prop_valid_mask.sum() < k + 2:
                    # Not enough samples for this k
                    prop_metrics[f"mae_k{k}"] = np.nan
                    prop_metrics[f"rmse_k{k}"] = np.nan
                    prop_metrics[f"neigh_var_k{k}"] = np.nan
                else:
                    mae, rmse = knn_regression_error(final_dist_matrix, final_property_values, k=k)
                    neigh_var = neighborhood_variance(final_dist_matrix, final_property_values, k=k)
                    prop_metrics[f"mae_k{k}"] = mae
                    prop_metrics[f"rmse_k{k}"] = rmse
                    prop_metrics[f"neigh_var_k{k}"] = neigh_var

            # Calculate Moran's I and global monotonicity (independent of k)
            moran_i, moran_p = morans_i(final_dist_matrix, final_property_values)
            spearman_rho, spearman_p = global_monotonicity(final_dist_matrix, final_property_values)

            prop_metrics.update({
                "morans_i": moran_i, 
                "morans_p": moran_p,
                "spearman_rho": spearman_rho,
                "spearman_p": spearman_p
            })
            all_metrics.append(prop_metrics)

            # --- TRUE INCREMENTAL SAVING ---
            # Save this exact row to the hard drive immediately
            single_df = pd.DataFrame([prop_metrics])
            if not metrics_csv_path.exists():
                single_df.to_csv(metrics_csv_path, index=False)
            else:
                # mode='a' appends to the file. header=False prevents repeating column names.
                single_df.to_csv(metrics_csv_path, mode='a', header=False, index=False)

            # Add to memory tracker so it isn't repeated if the loop restarts
            completed_metric_keys.add(metric_key)

            # Generate Plot (only for default k=10 to avoid excessive file generation)
            if embedding is not None and default_k in k_values:
                # Slice the embedding to match the structures that actually have this property
                final_embedding = embedding[prop_valid_mask]
                plot_path = prop_dir / metric_name
                # Skip if plot already exists
                if not plot_path.with_suffix('.png').exists():
                    plot_umap_colored(final_embedding, final_property_values, prop, metric_name, plot_path)

            # --- ADD THESE TWO LINES TO PREVENT 46GB GC OVERLAP ---
            del final_dist_matrix
            gc.collect()

        # C. Destroy the clean distance matrix and force garbage collection
        del clean_dist_matrix
        if embedding is not None:
            del embedding
        gc.collect()

    logger.info("Evaluation complete!")

if __name__ == "__main__":
    main()

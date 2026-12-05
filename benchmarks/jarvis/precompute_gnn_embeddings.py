#!/usr/bin/env python3
"""
Precompute GNN Node Embeddings for JARVIS Evaluation

This script runs live MatterVial inference on JARVIS structures and saves
the resulting node matrices to HDF5 for reuse in evaluation runs.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from pymatgen.core import Structure

_HERE = Path(__file__).parent
_XTALDIST_ROOT = _HERE.parent.parent  # Go up to XTALDIST root
_XTALDIST_SRC = _XTALDIST_ROOT / "src"
sys.path.insert(0, str(_XTALDIST_SRC))

# Import from the local jarvis_evaluation.py (copied to benchmarks/jarvis/)
from jarvis_evaluation import load_jarvis_data

# Import from elemental_embeddings_pipeline (still needed for dynamic embeddings)
# User must ensure elemental_embeddings_pipeline is in path or available
from phase5_dynamic_embeddings import extract_dynamic_embeddings_live, LIVE_MODELS_DEFAULT, MODELS, _MODEL_DIMS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_models_arg(models_arg: str) -> list[str]:
    """Parse --models argument into list of model names."""
    if models_arg == "ml39":
        return [m for m in MODELS if m != "ORB_v3"]
    elif models_arg == "orb":
        return ["ORB_v3"]
    else:
        # Custom comma-separated list
        models = [m.strip() for m in models_arg.split(",")]
        # Validate
        invalid = [m for m in models if m not in MODELS]
        if invalid:
            raise ValueError(f"Unknown models: {invalid}. Valid: {MODELS}")
        return models


def main():
    parser = argparse.ArgumentParser(
        description="Precompute GNN node embeddings for JARVIS evaluation"
    )
    parser.add_argument(
        "--jarvis-structures",
        type=Path,
        required=True,
        help="Path to jarvis_dft_3d_with_structures.csv"
    )
    parser.add_argument(
        "--jarvis-features",
        type=Path,
        required=True,
        help="Path to jarvis_dft_3d_mattervial_features.csv"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for embeddings HDF5 and metadata JSON"
    )
    parser.add_argument(
        "--models",
        type=str,
        default="ml39",
        choices=["ml39", "orb"],
        help="Model preset: ml39 (10 models, 576-dim) or orb (1 model, 256-dim). "
             "For custom list, use comma-separated names directly."
    )
    parser.add_argument(
        "--custom-models",
        type=str,
        default=None,
        help="Custom comma-separated model list (overrides --models)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2000,
        help="Batch size for GNN inference to prevent OOM (default: 2000)"
    )
    parser.add_argument(
        "--static-embeddings-dir",
        type=Path,
        default=None,
        help="Path to static embeddings directory for normalization params"
    )

    args = parser.parse_args()

    # Determine model set
    if args.custom_models:
        models = parse_models_arg(args.custom_models)
    else:
        models = parse_models_arg(args.models)

    logger.info(f"Using models: {models}")
    logger.info(f"Total embedding dimension: {sum(_MODEL_DIMS.get(m, 0) for m in models)}")

    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Load JARVIS data
    logger.info(f"Loading JARVIS structures from {args.jarvis_structures}...")
    df, structures = load_jarvis_data(
        args.jarvis_structures,
        args.jarvis_features,
        test_mode=False,
    )
    logger.info(f"Loaded {len(structures)} structures")

    # Load normalization params if available
    norm_params = None
    if args.static_embeddings_dir:
        norm_params_path = args.static_embeddings_dir / "normalization_params.json"
        if norm_params_path.exists():
            try:
                from utils.embedding_utils import load_normalization_params
                norm_params = load_normalization_params(norm_params_path)
                logger.info("Loaded normalization parameters")
            except ImportError:
                logger.warning("Could not import load_normalization_params, skipping normalization")

    # Run live GNN inference in batches
    batch_size = args.batch_size
    node_mats_raw = []
    logger.info(f"Extracting live embeddings in batches of {batch_size}...")

    # Initialize AtomicFeaturizer ONCE to avoid reloading models on every batch
    from mattervial.featurizers import AtomicFeaturizer
    logger.info(f"Initializing AtomicFeaturizer with models: {models}")
    featurizer = AtomicFeaturizer(models=models, verbose=False)
    logger.info("AtomicFeaturizer initialized (models loaded)")

    for i in range(0, len(structures), batch_size):
        batch_structs = structures[i:i + batch_size]
        logger.info(f"  GNN Inference: rows {i} to {min(i + batch_size, len(structures))} / {len(structures)}")

        # Extract chunk using the pre-initialized featurizer
        results = featurizer.get_features(batch_structs)
        if isinstance(results, dict):
            results = [results]

        batch_mats = []
        for res in results:
            try:
                parts = [np.array(res[m], dtype=np.float64) for m in models if m in res]
                batch_mats.append(np.hstack(parts) if parts else None)
            except Exception:
                batch_mats.append(None)

        node_mats_raw.extend(batch_mats)

        # Force memory cleanup
        del batch_structs, batch_mats, results
        gc.collect()

    # Apply Z-normalization if available
    if norm_params is not None:
        try:
            from jarvis_evaluation import _norm_slice_for_models
            mu_live, sigma_live = _norm_slice_for_models(models, norm_params)
            logger.info("Applying Z-normalization to embeddings")
            normed = []
            for nm in node_mats_raw:
                if nm is None:
                    normed.append(None)
                    continue
                try:
                    normed.append((nm - mu_live) / sigma_live)
                except Exception:
                    normed.append(None)
            node_mats_raw = normed
        except Exception as e:
            logger.warning(f"Failed to apply normalization: {e}")

    # Determine output filename
    if set(models) == set([m for m in MODELS if m != "ORB_v3"]):
        output_name = "gnn_embeddings_ml39.h5"
        metadata_name = "metadata_ml39.json"
    elif set(models) == set(["ORB_v3"]):
        output_name = "gnn_embeddings_orb.h5"
        metadata_name = "metadata_orb.json"
    else:
        # Custom model set - hash the model list for unique filename
        model_str = ",".join(sorted(models))
        hash_val = hash(model_str) % 10000
        output_name = f"gnn_embeddings_custom_{hash_val}.h5"
        metadata_name = f"metadata_custom_{hash_val}.json"

    output_path = args.output_dir / output_name
    metadata_path = args.output_dir / metadata_name

    # Save to HDF5
    logger.info(f"Saving embeddings to {output_path}...")
    with h5py.File(output_path, 'w') as f:
        # Create a group to hold individual embedding datasets
        emb_group = f.create_group('embeddings')

        valid_mask = []
        for i, nm in enumerate(node_mats_raw):
            if nm is None:
                # Create empty dataset for failed structures
                emb_group.create_dataset(str(i), data=np.array([], dtype=np.float32),
                                         compression='gzip', compression_opts=4)
                valid_mask.append(False)
            else:
                # Create dataset for each structure's embedding
                emb_group.create_dataset(str(i), data=nm.astype(np.float32),
                                         compression='gzip', compression_opts=4)
                valid_mask.append(True)

        # Save valid mask
        f.create_dataset('valid_mask', data=np.array(valid_mask, dtype=bool))

        # Save model list as attribute
        f.attrs['models'] = json.dumps(models)
        f.attrs['n_structures'] = len(node_mats_raw)
        f.attrs['embedding_dim'] = sum(_MODEL_DIMS.get(m, 0) for m in models)

    # Save metadata JSON
    metadata = {
        "models": models,
        "n_structures": len(node_mats_raw),
        "n_valid": sum(valid_mask),
        "embedding_dim": sum(_MODEL_DIMS.get(m, 0) for m in models),
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "environment": "ml39" if "ORB_v3" not in models else "orb",
    }

    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    logger.info(f"Saved metadata to {metadata_path}")
    logger.info(f"Precomputation complete: {sum(valid_mask)}/{len(node_mats_raw)} valid embeddings")


if __name__ == "__main__":
    main()

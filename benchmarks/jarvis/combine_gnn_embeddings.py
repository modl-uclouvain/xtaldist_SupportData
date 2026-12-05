#!/usr/bin/env python3
"""
Combine ML39 and ORB GNN Embeddings into Full 832-dim Embeddings

This script combines the ML39 (576-dim) and ORB (256-dim) precomputed embeddings
into a single 832-dim HDF5 file for use in evaluation runs.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np

_HERE = Path(__file__).parent
_XTALDIST_ROOT = _HERE.parent.parent  # Go up to XTALDIST root

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Combine ML39 and ORB GNN embeddings into full 832-dim embeddings"
    )
    parser.add_argument(
        "--ml39-path",
        type=Path,
        required=True,
        help="Path to gnn_embeddings_ml39.h5"
    )
    parser.add_argument(
        "--orb-path",
        type=Path,
        required=True,
        help="Path to gnn_embeddings_orb.h5"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: same as ml39-path directory)"
    )

    args = parser.parse_args()

    # Determine output directory
    if args.output_dir is None:
        output_dir = args.ml39_path.parent
    else:
        output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "gnn_embeddings_full.h5"
    metadata_path = output_dir / "metadata_full.json"

    logger.info(f"Loading ML39 embeddings from {args.ml39_path}")
    logger.info(f"Loading ORB embeddings from {args.orb_path}")

    # Load metadata (try JSON first, fallback to HDF5 attributes)
    # Precompute script saves as metadata_<name>.json, not <name>.json
    ml39_metadata_path = args.ml39_path.parent / f"metadata_{args.ml39_path.stem}.json"
    orb_metadata_path = args.orb_path.parent / f"metadata_{args.orb_path.stem}.json"

    if ml39_metadata_path.exists() and orb_metadata_path.exists():
        with open(ml39_metadata_path) as f:
            ml39_metadata = json.load(f)
        with open(orb_metadata_path) as f:
            orb_metadata = json.load(f)
    else:
        # Read from HDF5 attributes
        logger.warning("Metadata JSON not found, reading from HDF5 attributes")
        with h5py.File(args.ml39_path, 'r') as f:
            ml39_metadata = {
                'models': json.loads(f.attrs['models']),
                'n_structures': f.attrs['n_structures'],
                'embedding_dim': f.attrs['embedding_dim'],
                'n_valid': f['valid_mask'][:].sum(),
            }
        with h5py.File(args.orb_path, 'r') as f:
            orb_metadata = {
                'models': json.loads(f.attrs['models']),
                'n_structures': f.attrs['n_structures'],
                'embedding_dim': f.attrs['embedding_dim'],
                'n_valid': f['valid_mask'][:].sum(),
            }

    logger.info(f"ML39: {ml39_metadata['n_valid']}/{ml39_metadata['n_structures']} valid, {ml39_metadata['embedding_dim']}-dim")
    logger.info(f"ORB:  {orb_metadata['n_valid']}/{orb_metadata['n_structures']} valid, {orb_metadata['embedding_dim']}-dim")

    # Verify structure counts match
    if ml39_metadata['n_structures'] != orb_metadata['n_structures']:
        raise ValueError(
            f"Structure count mismatch: ML39 has {ml39_metadata['n_structures']}, "
            f"ORB has {orb_metadata['n_structures']}"
        )

    n_structures = ml39_metadata['n_structures']

    # Load embeddings
    with h5py.File(args.ml39_path, 'r') as f_ml39, h5py.File(args.orb_path, 'r') as f_orb:
        ml39_valid = f_ml39['valid_mask'][:]
        orb_valid = f_orb['valid_mask'][:]

        ml39_emb_group = f_ml39['embeddings']
        orb_emb_group = f_orb['embeddings']

        # Combine embeddings
        logger.info(f"Combining embeddings and saving to {output_path}...")
        with h5py.File(output_path, 'w') as f_out:
            emb_group = f_out.create_group('embeddings')

            valid_mask = []
            for i in range(n_structures):
                if ml39_valid[i] and orb_valid[i]:
                    # Both valid - concatenate
                    ml39_emb = ml39_emb_group[str(i)][:]
                    orb_emb = orb_emb_group[str(i)][:]
                    combined = np.hstack([ml39_emb, orb_emb])
                    emb_group.create_dataset(str(i), data=combined.astype(np.float32),
                                             compression='gzip', compression_opts=4)
                    valid_mask.append(True)
                elif ml39_valid[i] and not orb_valid[i]:
                    # Only ML39 valid - pad ORB with zeros
                    ml39_emb = ml39_emb_group[str(i)][:]
                    orb_pad = np.zeros((ml39_emb.shape[0], orb_metadata['embedding_dim']), dtype=np.float32)
                    combined = np.hstack([ml39_emb, orb_pad])
                    emb_group.create_dataset(str(i), data=combined,
                                             compression='gzip', compression_opts=4)
                    valid_mask.append(True)
                elif not ml39_valid[i] and orb_valid[i]:
                    # Only ORB valid - pad ML39 with zeros
                    orb_emb = orb_emb_group[str(i)][:]
                    ml39_pad = np.zeros((orb_emb.shape[0], ml39_metadata['embedding_dim']), dtype=np.float32)
                    combined = np.hstack([ml39_pad, orb_emb])
                    emb_group.create_dataset(str(i), data=combined,
                                             compression='gzip', compression_opts=4)
                    valid_mask.append(True)
                else:
                    # Neither valid - empty
                    emb_group.create_dataset(str(i), data=np.array([], dtype=np.float32),
                                             compression='gzip', compression_opts=4)
                    valid_mask.append(False)

            # Save valid mask
            f_out.create_dataset('valid_mask', data=np.array(valid_mask, dtype=bool))

            # Combine model lists
            full_models = ml39_metadata['models'] + orb_metadata['models']
            full_dim = ml39_metadata['embedding_dim'] + orb_metadata['embedding_dim']

            # Save attributes
            f_out.attrs['models'] = json.dumps(full_models)
            f_out.attrs['n_structures'] = n_structures
            f_out.attrs['embedding_dim'] = full_dim

    # Save metadata
    metadata = {
        "models": full_models,
        "n_structures": int(n_structures),
        "n_valid": int(sum(valid_mask)),
        "embedding_dim": int(full_dim),
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "environment": "combined",
        "sources": {
            "ml39": str(args.ml39_path),
            "orb": str(args.orb_path),
        }
    }

    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)

    logger.info(f"Saved metadata to {metadata_path}")
    logger.info(f"Combined embeddings: {sum(valid_mask)}/{n_structures} valid, {full_dim}-dim")
    logger.info("Combination complete")


if __name__ == "__main__":
    main()

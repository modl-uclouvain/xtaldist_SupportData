#!/usr/bin/env python3
"""
Subset the full-76K precomputed GNN node embeddings (``gnn_embeddings_full.h5``,
produced by ``precompute_gnn_embeddings.py`` + ``combine_gnn_embeddings.py``)
down to the locked E6 10K subsample, WITHOUT rerunning GNN inference.

``gnn_embeddings_full.h5`` indexes embeddings by row position in the full
JARVIS structures CSV (the order ``load_jarvis_data(..., test_mode=False)``
produces with no whitelist). ``run_e6_sweep_10k.py`` loads structures with
``jid_whitelist=locked_jids``, which is ``df_structures[df_structures["jid"]
.isin(whitelist)]`` -- i.e. a position-preserving filter of that same full
order. So we only need the boolean membership mask over the full CSV's row
order to pick out the matching entries and re-key them 0..N-1.

Usage:
    python subset_gnn_embeddings.py \
        --jarvis-structures data/jarvis_dft_3d_with_structures.csv \
        --full-embeddings-path gnn_embeddings/gnn_embeddings_full.h5 \
        --subsample-dir results \
        --output-path gnn_embeddings/gnn_embeddings_10k.h5

Writes:
    <output-path>  (same HDF5 schema as gnn_embeddings_full.h5, restricted to
                    the locked 10K jids, re-indexed 0..N-1 to match the order
                    run_e6_sweep_10k.py will load structures in)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE))
# Folder with the JARVIS CSVs (large, kept outside the repository).
_JARVIS_DATA = Path(os.environ.get(
    "XTALDIST_JARVIS_DATA",
    Path(os.environ.get("XTALDIST_EXPERIMENTS", _HERE.resolve().parents[2] / "xtaldist_experiments"))
    / "jarvis_evaluation" / "data"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Subset full-76K GNN embeddings to the locked 10K subsample")
    parser.add_argument("--jarvis-structures", type=Path,
                        default=_JARVIS_DATA / "jarvis_dft_3d_with_structures.csv")
    parser.add_argument("--full-embeddings-path", type=Path, required=True)
    parser.add_argument("--subsample-dir", type=Path, default=_HERE / "results")
    parser.add_argument("--output-path", type=Path, default=None,
                         help="Defaults to <full-embeddings-path parent>/gnn_embeddings_10k.h5")
    args = parser.parse_args()

    output_path = args.output_path or (args.full_embeddings_path.parent / "gnn_embeddings_10k.h5")

    lock_path = args.subsample_dir / "locked_subset_jids.json"
    with open(lock_path) as f:
        locked = json.load(f)
    locked_jids = set(locked["jids"])
    logger.info(f"Locked subsample: {len(locked_jids)} jids")

    logger.info(f"Reading jid column from {args.jarvis_structures} (full CSV order)...")
    df_structures = pd.read_csv(args.jarvis_structures, usecols=["jid"], low_memory=False)
    membership_mask = df_structures["jid"].isin(locked_jids).to_numpy()
    keep_positions = np.where(membership_mask)[0]
    logger.info(f"{len(keep_positions)}/{len(df_structures)} full-CSV rows match the locked subsample "
                f"({len(locked_jids) - len(keep_positions)} locked jids not found in the structures CSV, if nonzero)")

    with h5py.File(args.full_embeddings_path, "r") as f_in:
        full_valid = f_in["valid_mask"][:]
        emb_group_in = f_in["embeddings"]
        models = json.loads(f_in.attrs["models"])
        embedding_dim = int(f_in.attrs["embedding_dim"])

        if len(full_valid) != len(df_structures):
            raise ValueError(
                f"gnn_embeddings_full.h5 has {len(full_valid)} entries but the structures CSV has "
                f"{len(df_structures)} rows -- they must come from the exact same load_jarvis_data(test_mode=False) "
                f"call for the position mapping to be valid."
            )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(output_path, "w") as f_out:
            emb_group_out = f_out.create_group("embeddings")
            valid_mask_out = []
            for new_i, old_i in enumerate(keep_positions):
                if full_valid[old_i]:
                    data = emb_group_in[str(old_i)][:]
                    emb_group_out.create_dataset(str(new_i), data=data,
                                                  compression="gzip", compression_opts=4)
                    valid_mask_out.append(True)
                else:
                    emb_group_out.create_dataset(str(new_i), data=np.array([], dtype=np.float32),
                                                  compression="gzip", compression_opts=4)
                    valid_mask_out.append(False)

            f_out.create_dataset("valid_mask", data=np.array(valid_mask_out, dtype=bool))
            f_out.attrs["models"] = json.dumps(models)
            f_out.attrs["n_structures"] = len(keep_positions)
            f_out.attrs["embedding_dim"] = embedding_dim

    logger.info(f"Wrote {sum(valid_mask_out)}/{len(valid_mask_out)} valid embeddings to {output_path}")


if __name__ == "__main__":
    main()

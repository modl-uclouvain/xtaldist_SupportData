"""GPU featurization job (novelty_env): learned descriptors -> parquet.

Featurizes structures from a source set with one or more learned
featurizers reusing the BAM reference code verbatim (external/cftd):

  mace_pooled : mean-pooled invariant MACE-MP-0b3 node feats (unprojected)
  mace_proj128: cftd MaceFeatureWrapper output (random projection, 128-d)
  cftd_gnn    : cftd identity featurizer gcn_mp20_petti.pt (128-d, L2-normed)

Usage (novelty_env):
  python featurize_learned.py --source alex_mp20:val --n 2000 \
      --out data/features/alexmp20_val_2k.parquet --which mace_pooled,mace_proj128,cftd_gnn
  python featurize_learned.py --source pkl:structures.pkl --ids ids.txt ...
  python featurize_learned.py --source alexandria_pairs:t5_3 ... (B5 pairs)

Run with the novelty_env interpreter on a GPU node.
"""

from __future__ import annotations

import argparse
import logging
import os
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent))          # benchmark package root (utils/)
sys.path.insert(0, str(BASE))               # this dir
from ndutils.paths import CFTD_REPO, XTALMET_DIR  # noqa: E402
from ndutils.structures import load_alex_mp20, load_mp20, load_xtalmet  # noqa: E402

sys.path.insert(0, str(CFTD_REPO))          # the cloned cftd package

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("featurize_learned")


def _load_structures(spec: str, n: int | None, seed: int):
    """spec: 'alex_mp20:<split>' | 'mp20:<split>' | 'xtalmet:<name>' | 'pkl:<path>'."""
    kind, _, arg = spec.partition(":")
    if kind == "alex_mp20":
        return load_alex_mp20(arg, n=n, seed=seed)
    if kind == "mp20":
        return load_mp20(arg, n=n, seed=seed)
    if kind == "xtalmet":
        structs = load_xtalmet(arg)
        labels = pd.DataFrame({"material_id": [f"{arg}-{i}" for i in range(len(structs))]})
        if n:
            structs = structs[:n]
            labels = labels.iloc[:n]
        return structs, labels
    if kind == "pkl":
        with open(arg, "rb") as fh:
            payload = pickle.load(fh)
        if isinstance(payload, dict):
            structs = payload["structures"]
            ids = payload.get("ids", [f"row{i}" for i in range(len(structs))])
        else:
            structs = payload
            ids = [f"row{i}" for i in range(len(structs))]
        if n:
            structs, ids = structs[:n], ids[:n]
        return structs, pd.DataFrame({"material_id": ids})
    raise ValueError(f"unknown source {spec!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    ap.add_argument("--which", default="mace_pooled,mace_proj128,cftd_gnn")
    ap.add_argument("--mace-model", default="medium-0b3")
    ap.add_argument("--mace-cutoff", type=float, default=6.0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from torch_geometric.data import Batch
    from torch_geometric.nn import global_mean_pool
    from CFTD.gcn import EquivariantCrystalGCN
    from CFTD.mace_wrapper import MaceFeatureWrapper
    from CFTD.utils import structure_to_graph

    device = args.device if torch.cuda.is_available() else "cpu"
    which = {w.strip() for w in args.which.split(",") if w.strip()}
    structures, labels = _load_structures(args.source, args.n, args.seed)
    logger.info("Loaded %d structures from %s", len(structures), args.source)

    gnn = None
    if "cftd_gnn" in which:
        gnn = EquivariantCrystalGCN(hidden_dim=128, num_rbf=128, n_layers=3).to(device)
        gnn.load_state_dict(torch.load(
            str(CFTD_REPO / "checkpoints" / "gcn_mp20_petti.pt"),
            map_location="cpu", weights_only=False))
        gnn.eval()

    mace_wrapper = None
    if {"mace_pooled", "mace_proj128"} & which:
        mace_wrapper = MaceFeatureWrapper(
            model_name=args.mace_model, device=device, projection_dim=128)

    pooled_rows, proj_rows, gnn_rows = [], [], []
    bs = args.batch_size
    with torch.no_grad():
        for start in range(0, len(structures), bs):
            chunk = structures[start:start + bs]
            try:
                if gnn is not None:
                    gb = Batch.from_data_list(
                        [structure_to_graph(s) for s in chunk]).to(device)
                    gb.x = gb.x.long()
                    gb.edge_index = gb.edge_index.long()
                    gb.batch = gb.batch.long()
                    gnn_rows.append(F.normalize(gnn(gb), dim=1).cpu().numpy())

                if mace_wrapper is not None:
                    mb = Batch.from_data_list(
                        [structure_to_graph(s, cutoff=args.mace_cutoff)
                         for s in chunk]).to(device)
                    proj = mace_wrapper(mb)                      # 128-d projected
                    if "mace_proj128" in which:
                        proj_rows.append(proj.cpu().numpy())
                    if "mace_pooled" in which:
                        inp = mace_wrapper._to_mace_input(mb)
                        out = mace_wrapper.model(
                            inp, compute_force=False, compute_virials=False,
                            compute_stress=False, compute_displacement=False)
                        nf = torch.clamp(out["node_feats"], -10.0, 10.0)
                        pooled_rows.append(
                            global_mean_pool(nf, mb.batch).cpu().numpy())
            except Exception as exc:
                logger.warning("batch %d failed: %s", start, exc)
                nb = len(chunk)
                if "cftd_gnn" in which:
                    gnn_rows.append(np.full((nb, 128), np.nan))
                if "mace_proj128" in which:
                    proj_rows.append(np.full((nb, 128), np.nan))
                if "mace_pooled" in which:
                    pooled_rows.append(None)
            if start % (bs * 25) == 0:
                logger.info("%d/%d", start, len(structures))

    out = pd.DataFrame({
        "material_id": labels["material_id"].astype(str).values[:len(structures)],
    })
    if "cftd_gnn" in which and gnn_rows:
        out["cftd_gnn"] = list(np.vstack(gnn_rows))
    if "mace_proj128" in which and proj_rows:
        out["mace_proj128"] = list(np.vstack(proj_rows))
    if "mace_pooled" in which and pooled_rows:
        good = [r for r in pooled_rows if r is not None]
        mat = np.vstack(good) if good else np.empty((0, 0))
        if len(mat) == len(structures):
            out["mace_pooled"] = list(mat)
        else:
            logger.warning("mace_pooled incomplete (%d/%d rows) — column dropped",
                           len(mat), len(structures))
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    # atomic write: temp+rename so concurrent array tasks never expose a
    # partial parquet to the skip-check
    tmp = outp.with_suffix(outp.suffix + f".tmp{os.getpid()}")
    out.to_parquet(tmp, index=False)
    os.replace(tmp, outp)
    logger.info("Wrote %s (%d rows, cols=%s)", outp, len(out),
                [c for c in out.columns if c != "material_id"])


if __name__ == "__main__":
    main()

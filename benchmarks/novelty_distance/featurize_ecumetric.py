"""GPU featurization job (ecumetric_env): SPACE ecumetric -> parquet.

Computes the released MAD-CORE ecumetric descriptor
(huggingface.co/lab-cosmo/ecumetric, ecumetric_model.pt) for a source
set: per-atom ``feature`` output pooled as mean + population std ->
512-d, then scaled by reproduce/ecumetric_scaler.npz exactly as in the
official build_explorer.py::

    descriptor = cat([mean(f), sqrt(mean((f-mean)^2))])
    scaled     = (descriptor - scaler["mean"]) / scaler["scale"]

Usage (ecumetric_env, GPU node):
  python featurize_ecumetric.py --source pkl:data/n4_cache/alex_mp20_val_8000.pkl \
      --out data/features/b4_ecumetric.parquet
"""

from __future__ import annotations

import argparse
import logging
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent))
sys.path.insert(0, str(BASE))
from ndutils.paths import DATA_DIR  # noqa: E402
from ndutils.structures import load_alex_mp20, load_mp20  # noqa: E402

from metatomic.torch import (load_atomistic_model, systems_to_torch,  # noqa: E402
                             ModelEvaluationOptions, ModelOutput)
import vesin.metatomic  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("ecumetric_feat")

MODEL_PT = DATA_DIR / "ecumetric" / "ecumetric_model.pt"
SCALER = DATA_DIR / "ecumetric" / "ecumetric_scaler.npz"


def _load_structures(spec: str, n: int | None, seed: int):
    kind, _, arg = spec.partition(":")
    if kind == "alex_mp20":
        return load_alex_mp20(arg, n=n, seed=seed)
    if kind == "mp20":
        return load_mp20(arg, n=n, seed=seed)
    if kind == "pkl":
        with open(arg, "rb") as fh:
            payload = pickle.load(fh)
        structs = payload["structures"]
        ids = payload.get("ids", [f"row{i}" for i in range(len(structs))])
        if n:
            structs, ids = structs[:n], ids[:n]
        return structs, pd.DataFrame({"material_id": ids})
    raise ValueError(f"unknown source {spec!r}")


def pool512(feature_values: torch.Tensor, system_index: torch.Tensor,
            n_systems: int) -> torch.Tensor:
    """mean + population std over atoms of each system -> (n_systems, 512)."""
    d = feature_values.shape[1]
    dev = feature_values.device
    counts = torch.zeros(n_systems, dtype=feature_values.dtype, device=dev)
    counts = counts.index_add(
        0, system_index, torch.ones_like(feature_values[:, 0])).reshape(-1, 1)
    totals = torch.zeros(n_systems, d, dtype=feature_values.dtype, device=dev)
    mean = totals.index_add(0, system_index, feature_values) / counts
    centered = feature_values - mean[system_index]
    variance = totals.index_add(0, system_index, centered * centered) / counts
    return torch.cat([mean, torch.sqrt(variance)], dim=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available()
                    else "cpu")
    args = ap.parse_args()

    structs, labels = _load_structures(args.source, args.n, args.seed)
    ids = labels["material_id"].tolist()
    logger.info("featurizing %d structures on %s", len(structs), args.device)

    model = load_atomistic_model(str(MODEL_PT))
    dtype = {"float64": torch.float64, "float32": torch.float32}[
        model.capabilities().dtype]
    model = model.to(args.device)
    sc = np.load(SCALER)
    s_mean = torch.as_tensor(np.asarray(sc["mean"]), dtype=torch.float64)
    s_scale = float(np.asarray(sc["scale"]))
    logger.info("model dtype %s; scaler mean %s scale %.4f",
                dtype, s_mean.shape, s_scale)

    opts = ModelEvaluationOptions(
        outputs={"feature": ModelOutput(per_atom=True)})
    feats = np.full((len(structs), 512), np.nan)
    t0 = time.time()
    for i0 in range(0, len(structs), args.batch):
        batch = structs[i0:i0 + args.batch]
        systems = [systems_to_torch(s.to_ase_atoms()).to(dtype)
                   for s in batch]
        for s_ in systems:
            vesin.metatomic.compute_requested_neighbors(
                s_, "Angstrom", model)
        systems = [s_.to(args.device) for s_ in systems]
        with torch.no_grad():
            outs = model(systems, opts, check_consistency=False)
        block = outs["feature"].block()
        pooled = pool512(block.values,
                         block.samples.column("system"), len(batch))
        scaled = ((pooled.double().cpu() - s_mean) / s_scale).numpy()
        feats[i0:i0 + len(batch)] = scaled
        if (i0 // args.batch) % 20 == 0:
            done = i0 + len(batch)
            logger.info("%d/%d (%.1f/s)", done, len(structs),
                        done / (time.time() - t0))

    out = pd.DataFrame({"material_id": ids,
                        "ecumetric": [r for r in feats]})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out)
    logger.info("wrote %s (%d valid rows)", args.out,
                int(np.isfinite(feats).all(1).sum()))


if __name__ == "__main__":
    main()

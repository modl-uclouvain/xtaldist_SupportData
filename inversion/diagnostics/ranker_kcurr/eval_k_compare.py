"""Compare Wyckoff rankers on the same test negatives at several K.

The negatives of each test structure are a fixed pool (sample_neg_pool, first K used), so every
checkpoint sees identical candidate lists. Also reports how many test structures have a negative
whose candidate vector is identical to the true one (such items cannot be ranked first reliably),
and top-1 restricted to structures without such a duplicate.

Usage: python eval_k_compare.py --cache <test.h5> --ckpt name=path [...] --ks 16 64 256 --out x.json
Data (caches, checkpoints, run outputs) are read from $XTALDIST_INV (default inversion/results/raw, which does
not hold them); XTALDIST_INV must point to the full run directory (xtaldist_inv). Code is imported from inversion/.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

INV = Path(os.environ.get("XTALDIST_INV", Path(__file__).resolve().parents[2] / "results" / "raw"))
CODE = Path(__file__).resolve().parents[2]  # inversion/
sys.path.insert(0, str(CODE / "wyckoff"))
sys.path.insert(0, str(CODE / "common"))
import train_wyckoff_ranker as T  # noqa: E402
from wyckoff_ranker import WyckoffRanker  # noqa: E402


def duplicate_flags(ds, k):
    flags = np.zeros(len(ds), bool)
    for n, src in enumerate(ds.indices):
        src = int(src)
        cands = ds.pair_candidates[ds.pair_keys[int(ds.sample_pair_id[src])]]
        true = cands[int(ds.sample_target_idx[src])]
        neg = ds.sample_neg_pool[src][:k]
        neg = neg[neg >= 0]
        flags[n] = bool(len(neg)) and bool((cands[neg] == true).all(1).any())
    return flags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--ckpt", nargs="+", required=True)
    ap.add_argument("--ks", type=int, nargs="+", default=[16, 64, 256])
    ap.add_argument("--k", type=int, default=200)
    ap.add_argument("--k_lat", type=int, default=200)
    ap.add_argument("--comp_dim", type=int, default=832)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    device = torch.device("cuda")
    ds = T.WyckoffNegativeSamplingDataset(
        args.cache, k=args.k, k_lat=args.k_lat, max_atoms=20, comp_dim=args.comp_dim,
        max_candidates=50000, timeout=30.0, limit=None, wyckoff_cache_dir=INV / "cache",
        k_max=256, k_negatives=16, seed=42)
    out = {"cache": str(args.cache), "n": len(ds), "dup": {}, "models": {}}
    dup = {k: duplicate_flags(ds, k) for k in args.ks}
    for k in args.ks:
        out["dup"][k] = float(dup[k].mean())
        print(f"K={k}: test structures with an identical negative {dup[k].mean():.4f}", flush=True)
    for spec in args.ckpt:
        name, path = spec.split("=", 1)
        ck = torch.load(path, map_location=device, weights_only=False)
        model = WyckoffRanker(seq_len=args.k, k_lat=args.k_lat, comp_dim=ds.comp_dim,
                              gauss_dim=ds.gauss_dim, max_atoms=20, dropout=0.1).to(device)
        model.load_state_dict(ck["model_state_dict"])
        model.eval()
        res = {"epoch": ck.get("epoch")}
        for k in args.ks:
            ds.set_k_negatives(k)
            loader = T.build_loader(ds, 64, 4, False, True)
            top1_items, n_seen = [], 0
            with torch.no_grad():
                m = T.run_epoch(model, loader, None, None, device, False, False)
                # per-item top-1 for the duplicate-free subset
                for b in T.build_loader(ds, 64, 4, False, True):
                    s = model(b["r_vector"].to(device), b["lattice_params"].to(device),
                              b["count"].to(device), b["sg"].to(device), b["candidates"].to(device))
                    s = s.masked_fill(~b["candidate_mask"].to(device), float("-inf"))
                    top1_items.append((s.argmax(1) == 0).cpu().numpy())
            t1 = np.concatenate(top1_items)
            m["top1_no_dup"] = float(t1[~dup[k]].mean())
            res[k] = m
            print(f"{name} K={k}: top1 {m['top1']:.4f} top5 {m['top5']:.4f} mrr {m['mrr']:.4f} "
                  f"loss {m['loss']:.4f} | top1 without identical negatives {m['top1_no_dup']:.4f}",
                  flush=True)
        out["models"][name] = res
    args.out.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

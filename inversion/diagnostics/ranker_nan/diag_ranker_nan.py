"""Diagnose NaN training losses of the Wyckoff ranker on the rebuilt k=200 caches.
Replays the first epochs of train_wyckoff_ranker.py (same dataset, collate, model, loss,
optimizer, GradScaler, seed, K schedule) for one variant and logs NaN batches.
Read-only on caches and code.
Data (caches, checkpoints, run outputs) are read from $XTALDIST_INV (default inversion/results/raw, which does
not hold them); XTALDIST_INV must point to the full run directory (xtaldist_inv). Code is imported from inversion/."""
import argparse, json, math, os, sys, time
from pathlib import Path

INV = Path(os.environ.get("XTALDIST_INV", Path(__file__).resolve().parents[2] / "results" / "raw"))
CODE = Path(__file__).resolve().parents[2]  # inversion/
sys.path[:0] = [str(CODE / "wyckoff"), str(CODE / "common"), str(CODE)]
import numpy as np
import torch
import train_wyckoff_ranker as T
from wyckoff_ranker import WyckoffRanker

C = INV / "cache"
MANNEBACK_CACHE = Path("/path/to/xtaldist_workspace/manneback_xtaldist_inv/xtaldist_inv/cache")
VARIANTS = {
    "A_rebuilt_unreduced_amp": dict(cache=C / "train_full_mattervial_pca_d40_k200_klat200_compmattervial_v20261117_cache.h5",
                                    lattice_key="lattice_params_unreduced", amp=True, neg_dir=C),
    "B_rebuilt_unreduced_fp32": dict(cache=C / "train_full_mattervial_pca_d40_k200_klat200_compmattervial_v20261117_cache.h5",
                                     lattice_key="lattice_params_unreduced", amp=False, neg_dir=C),
    "C_rebuilt_niggli_amp": dict(cache=C / "train_full_mattervial_pca_d40_k200_klat200_compmattervial_v20261117_cache.h5",
                                 lattice_key="lattice_params", amp=True, neg_dir=C),
    "D_july_amp": dict(cache=C / "train_full_mattervial_pca_d40_k200_klat200_compmattervial_cache.h5",
                       lattice_key="lattice_params", amp=True, neg_dir=MANNEBACK_CACHE),
}


class DS(T.WyckoffNegativeSamplingDataset):
    lattice_key = "lattice_params"

    def __getitem__(self, index):
        item = super().__getitem__(index)
        src = int(self.indices[index])
        item["row"] = torch.tensor(src)
        if self.lattice_key != "lattice_params":
            item["lattice_params"] = torch.from_numpy(
                np.asarray(self._get_file()[self.lattice_key][src], dtype=np.float32))
        return item


def collate(batch):
    out = T.collate_negatives(batch)
    out["row"] = torch.stack([b["row"] for b in batch])
    return out


def first_nonfinite_module(model, inputs, amp):
    hits, hooks = [], []
    def hook(name):
        def f(mod, inp, out):
            outs = out if isinstance(out, (tuple, list)) else (out,)
            for o in outs:
                if torch.is_tensor(o) and o.is_floating_point() and not torch.isfinite(o).all():
                    hits.append((name, type(mod).__name__, str(o.dtype),
                                 float(torch.nan_to_num(o.float(), nan=0, posinf=0, neginf=0).abs().max())))
                    break
        return f
    for name, m in model.named_modules():
        if name:
            hooks.append(m.register_forward_hook(hook(name)))
    with torch.no_grad(), torch.autocast(device_type="cuda", enabled=amp):
        scores = model(*inputs)
    for h in hooks:
        h.remove()
    return hits[:5], bool(torch.isfinite(scores).all())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=list(VARIANTS))
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    a = ap.parse_args()
    v = VARIANTS[a.variant]
    T.set_seed(42)
    dev = torch.device("cuda")
    ds = DS(v["cache"], k=200, k_lat=200, max_atoms=20, comp_dim=832, max_candidates=50000, timeout=30.0,
            limit=None, wyckoff_cache_dir=v["neg_dir"], k_max=256, k_negatives=16, seed=42)
    ds.lattice_key = v["lattice_key"]
    loader = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=True, num_workers=4, pin_memory=True,
                                         collate_fn=collate, persistent_workers=True, prefetch_factor=2)
    model = WyckoffRanker(seq_len=200, k_lat=200, comp_dim=ds.comp_dim, gauss_dim=ds.gauss_dim,
                          max_atoms=20, dropout=0.1).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=v["amp"])
    log = {"variant": a.variant, "n_samples": len(ds), "comp_dim": ds.comp_dim, "gauss_dim": ds.gauss_dim,
           "epochs": [], "nan_batches": [], "params_nonfinite_at": None}
    out_path = a.out / f"{a.variant}.json"
    step = 0
    t0 = time.time()
    for epoch in range(1, a.epochs + 1):
        k = min(16 * 2 ** ((epoch - 1) // 5), 256)
        ds.set_k_negatives(k)
        model.train(True)
        n = n_nan = 0; loss_sum = 0.0; recent = []
        lat_max_nan, lat_max_ok = 0.0, 0.0
        for batch in loader:
            step += 1; n += 1
            x = [batch[key].to(dev, non_blocking=True) for key in ("r_vector", "lattice_params", "count", "sg", "candidates")]
            mask = batch["candidate_mask"].to(dev); tgt = batch["target_position"].to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=v["amp"]):
                scores = model(*x)
                loss = T.negative_sampling_loss(scores, mask, tgt)
            lat_max = float(x[1].abs().max())
            if not torch.isfinite(loss):
                n_nan += 1; recent.append(1); lat_max_nan = max(lat_max_nan, lat_max)
                if len(log["nan_batches"]) < 5:
                    hits, finite_eval = first_nonfinite_module(model, x, v["amp"])
                    model.train(True)
                    log["nan_batches"].append({
                        "epoch": epoch, "step": step, "rows": batch["row"].tolist(),
                        "r_absmax": float(x[0].abs().max()), "lattice_absmax": lat_max,
                        "lattice_min_angle": float(x[1][:, 3:].min()),
                        "n_candidates_max": int(mask.sum(1).max()), "n_candidates_min": int(mask.sum(1).min()),
                        "scores_finite": bool(torch.isfinite(scores).all()),
                        "masked_rows_all_nonfinite": int((~torch.isfinite(scores.masked_fill(~mask, 0)).all(1)).sum()),
                        "first_nonfinite_modules": hits, "eval_mode_forward_finite": finite_eval,
                        "params_finite": all(bool(torch.isfinite(p).all()) for p in model.parameters()),
                        "scaler_scale": float(scaler.get_scale()) if v["amp"] else None})
                    print("NaN batch", json.dumps(log["nan_batches"][-1])[:600], flush=True)
                continue
            recent.append(0); lat_max_ok = max(lat_max_ok, lat_max)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(opt); scaler.update()
            loss_sum += float(loss)
            if step % 100 == 0 and log["params_nonfinite_at"] is None:
                bad = [nm for nm, p in model.named_parameters() if not torch.isfinite(p).all()]
                if bad:
                    log["params_nonfinite_at"] = {"step": step, "epoch": epoch, "params": bad[:10]}
                    print("non-finite params", log["params_nonfinite_at"], flush=True)
            if len(recent) > 500 and sum(recent[-500:]) > 450:
                break
        ep = {"epoch": epoch, "K": k, "steps": n, "nan": n_nan, "mean_finite_loss": loss_sum / max(1, n - n_nan),
              "scaler_scale": float(scaler.get_scale()) if v["amp"] else None,
              "lattice_absmax_finite_batches": lat_max_ok, "lattice_absmax_nan_batches": lat_max_nan,
              "minutes": (time.time() - t0) / 60}
        log["epochs"].append(ep)
        print(json.dumps(ep), flush=True)
        out_path.write_text(json.dumps(log, indent=1))
        if len(recent) > 500 and sum(recent[-500:]) > 450:
            log["stopped"] = f"over 90% NaN in last 500 steps of epoch {epoch}"
            out_path.write_text(json.dumps(log, indent=1)); break


if __name__ == "__main__":
    main()

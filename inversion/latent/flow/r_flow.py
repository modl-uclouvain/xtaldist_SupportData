"""Generative model over R_ext vectors (2026-11-26; option b of xtaldist-dev/reports/LATENT_GENERATIVE_OPTIONS_20261126.md).

Model: conditional flow matching (rectified flow) on standardised R_ext (k = 50, 187 dimensions; training mean and
standard deviation), conditioned on the atom count N (1..20). Velocity network: residual MLP (width 1024, 6
blocks, SiLU, LayerNorm) with Fourier time features and an N embedding; EMA of the weights (0.999).
  x_t = (1 - t) e + t x,  e ~ N(0, I),  target velocity x - e,  t ~ U(0, 1)
Data: Alex-MP-20 training split cache (rows with a recovered cell). Validation loss on the validation split cache
(no reported number uses it) selects the checkpoint.
Sampling: Euler integration of the EMA network, 200 steps, from e ~ N(0, I).

Subcommands (orb_env, GPU):
  train  --steps 60000 [--test]                    -> flow/ckpt/{best,last}.pt, flow/ckpt/train_log.csv
  sample --per-n 60 --nmin 2 --nmax 12 [--seed 0]  -> latent/l3/flow/ (same layout as l3_make_cache.py, so that
         run_staged.sh and l3_analyse.py apply unchanged): l3_cache.h5, l3_gt.parquet, l3_rows.csv, l3_N{NN}.npy
Nominal labels for the pipeline's diagnostics are those of the nearest training vector of the same N (standardised
L2); d_nn is that distance. Reference scale per N: d_nn_test, the median distance of test-split vectors of the same N
to their nearest training vector (novel real crystals). The cell is recovered from the sampled lattice block
without the exactness gate (as in L1/L3).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
LAT = HERE.parent
INV = LAT.parent
CACHE = INV / "common" / "cache"
TRAIN = CACHE / "train_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5"
VAL = CACHE / "val_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5"
TEST = CACHE / "test_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5"
CKPT = HERE / "ckpt"
TRAIN_PQ = INV / "data" / "alex_mp_20" / "train.parquet"  # rows aligned with TRAIN (after the >= 2 sites filter)
OUT = LAT / "l3" / "flow"
NMAX_MODEL = 20


def load(path):
    with h5py.File(path, "r") as f:
        x = f["r_vector"][:].astype(np.float32)
        n = f["count"][:].astype(np.int64)
        ok = np.isfinite(f["lattice_params"][:]).all(1) & np.isfinite(x).all(1) & (n <= NMAX_MODEL)
    return x, n, ok


class Net(nn.Module):
    def __init__(self, d=187, w=1024, blocks=6, dropout=0.0):
        super().__init__()
        self.dropout = dropout  # on each residual branch, functional (same state_dict keys as without dropout)
        self.inp = nn.Linear(d, w)
        self.temb = nn.Sequential(nn.Linear(64, w), nn.SiLU(), nn.Linear(w, w))
        self.nemb = nn.Embedding(NMAX_MODEL + 1, w)
        self.blocks = nn.ModuleList(nn.Sequential(nn.LayerNorm(w), nn.Linear(w, w), nn.SiLU(), nn.Linear(w, w))
                                    for _ in range(blocks))
        self.out = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, d))

    def forward(self, x, t, n):
        f = torch.exp(torch.linspace(0, math.log(1000), 32, device=x.device))
        tf = torch.cat([torch.sin(t[:, None] * f), torch.cos(t[:, None] * f)], -1)
        h = self.inp(x) + self.temb(tf) + self.nemb(n)
        for b in self.blocks:
            h = h + (nn.functional.dropout(b(h), self.dropout, self.training) if self.dropout > 0 else b(h))
        return self.out(h)


def fm_loss(net, x, n):
    e = torch.randn_like(x)
    t = torch.rand(len(x), device=x.device)
    xt = (1 - t[:, None]) * e + t[:, None] * x
    return ((net(xt, t, n) - (x - e)) ** 2).mean()


def train(args):
    dev = "cuda"
    torch.manual_seed(0)
    x, n, ok = load(TRAIN)
    x, n = x[ok], n[ok]
    mu, sd = x.mean(0), x.std(0)
    sd[sd == 0] = 1.0
    xv, nv, okv = load(VAL)
    xv, nv = xv[okv], nv[okv]
    if args.test:
        x, n, xv, nv = x[:20000], n[:20000], xv[:4000], nv[:4000]
    X = torch.tensor((x - mu) / sd, device=dev)
    N = torch.tensor(n, device=dev)
    Xv = torch.tensor((xv - mu) / sd, device=dev)
    Nv = torch.tensor(nv, device=dev)
    print(f"train {len(X)} val {len(Xv)}", flush=True)
    net = Net(w=args.width, blocks=args.blocks, dropout=args.dropout).to(dev)
    ema = Net(w=args.width, blocks=args.blocks, dropout=args.dropout).to(dev)
    ema.load_state_dict(net.state_dict())
    ema.eval()  # validation loss without dropout (no effect at dropout 0)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
    CKPT.mkdir(exist_ok=True)
    tag = "_test" if args.test else ""
    log = open(CKPT / f"train_log{tag}.csv", "w", newline="")
    w = csv.writer(log)
    w.writerow(["step", "train_loss", "val_loss_ema", "elapsed_s"])
    best, best_step, t0, run = float("inf"), 0, time.time(), []
    g = torch.Generator(device=dev).manual_seed(1)
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, len(X), (args.batch,), device=dev)
        loss = fm_loss(net, X[idx], N[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), net.parameters()):
                pe.mul_(0.999).add_(p, alpha=0.001)
        run.append(loss.item())
        if step % args.eval_every == 0 or step == args.steps:
            torch.manual_seed(123)  # same noise and times for every evaluation
            with torch.no_grad():
                vl = np.mean([fm_loss(ema, Xv[i:i + 8192], Nv[i:i + 8192]).item() for i in range(0, len(Xv), 8192)])
            w.writerow([step, float(np.mean(run)), float(vl), round(time.time() - t0)])
            log.flush()
            print(f"step {step} train {np.mean(run):.4f} val(ema) {vl:.4f} {time.time() - t0:.0f}s", flush=True)
            run = []
            state = {"ema": ema.state_dict(), "mu": mu, "sd": sd, "step": step, "val_loss": float(vl),
                     "args": vars(args)}
            torch.save(state, CKPT / f"last{tag}.pt")
            if vl < best:
                best, best_step = vl, step
                torch.save(state, CKPT / f"best{tag}.pt")
            if args.patience and step - best_step >= args.patience * args.eval_every:
                print(f"early stop at step {step}: no improvement for {args.patience} evaluations", flush=True)
                break
    print(f"best val loss {best:.4f}", flush=True)
    (CKPT / f"done{tag}.json").write_text(json.dumps({"best_val_loss": float(best), "best_step": best_step,
                                                      "last_step": step, "args": {k: str(v) for k, v in vars(args).items()}}))


@torch.no_grad()
def sample_vectors(net, n_cond, steps, dev, seed, temp=1.0):
    g = torch.Generator(device=dev).manual_seed(seed)
    z = temp * torch.randn(len(n_cond), 187, device=dev, generator=g)
    nt = torch.tensor(n_cond, device=dev)
    for i in range(steps):
        t = torch.full((len(z),), i / steps, device=dev)
        z = z + net(z, t, nt) / steps
    return z.cpu().numpy()


def nearest(Zq, nq, Z, n, dev):
    """Nearest vector of the same N in Z (standardised); returns (index into Z, distance)."""
    idx, dist = np.empty(len(Zq), np.int64), np.empty(len(Zq))
    for N in np.unique(nq):
        q = np.flatnonzero(nq == N)
        m = np.flatnonzero(n == N)
        A = torch.tensor(Z[m], device=dev)
        for s in range(0, len(q), 1024):
            B = torch.tensor(Zq[q[s:s + 1024]], device=dev)
            d = torch.cdist(B, A)
            dd, j = d.min(1)
            idx[q[s:s + 1024]] = m[j.cpu().numpy()]
            dist[q[s:s + 1024]] = dd.cpu().numpy()
    return idx, dist


def sample(args):
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    sys.path[:0] = [str(LAT)]
    from l1_make_noisy_cache import recover
    dev = "cuda"
    st = torch.load(CKPT / args.ckpt, map_location=dev, weights_only=False)
    sa = st["args"]  # architecture of the checkpoint (keys absent in checkpoints written before 2026-12-03: defaults)
    net = Net(w=sa.get("width", 1024), blocks=sa.get("blocks", 6)).to(dev)
    net.load_state_dict(st["ema"])
    net.eval()
    mu, sd = st["mu"].astype(np.float64), st["sd"].astype(np.float64)
    ncond = np.repeat(np.arange(args.nmin, args.nmax + 1), args.per_n)
    Zs = sample_vectors(net, ncond, args.steps, dev, args.seed, args.temp).astype(np.float64)
    xtr, ntr, oktr = load(TRAIN)
    tr_rows = np.flatnonzero(oktr)
    Ztr = ((xtr[oktr] - mu) / sd).astype(np.float32)
    j, d = nearest(Zs.astype(np.float32), ncond, Ztr, ntr[oktr], dev)
    xte, nte, okte = load(TEST)
    sel = okte & (nte >= args.nmin) & (nte <= args.nmax)
    Zte = ((xte[sel] - mu) / sd).astype(np.float32)
    jte, dte = nearest(Zte, nte[sel], Ztr, ntr[oktr], dev)
    blocks = {"geometric": slice(0, 51), "chemical": slice(51, 101), "lattice": slice(101, 152),
              "composition": slice(152, 182), "gaussian": slice(182, 187)}
    block_ratio = {}
    for b, sl in blocks.items():
        ds = np.median(np.linalg.norm(Zs[:, sl] - Ztr[j][:, sl], axis=1))
        dt = np.median(np.linalg.norm(Zte[:, sl] - Ztr[jte][:, sl], axis=1))
        block_ratio[b] = {"sample": float(ds), "test": float(dt), "ratio": float(ds / dt)}
    ref = {int(N): float(np.median(dte[nte[sel] == N])) for N in np.unique(nte[sel])}
    x = mu + sd * Zs
    with ProcessPoolExecutor(args.n_jobs) as ex:
        lat = list(ex.map(recover, x, chunksize=4))
    src = tr_rows[j]  # rows of the training cache / filtered training parquet
    out = OUT.parent / args.out_name if args.out_name else (OUT if not args.test else OUT.parent / "flowtest")
    out.mkdir(parents=True, exist_ok=True)
    KEYS = ("count", "sg", "wyckoff_hist", "composition_histogram", "assignment_matrix", "r_vector", "lattice_params")
    with h5py.File(TRAIN, "r") as f, h5py.File(out / "l3_cache.h5", "w") as g:
        u, inv = np.unique(src, return_inverse=True)
        for k in KEYS:
            g.create_dataset(k, data=f[k][u][inv])
        g["r_vector"][...] = x.astype(g["r_vector"].dtype)
        g["lattice_params"][...] = np.array([l[0] for l in lat], np.float32)
    meta = pd.DataFrame({"N": ncond, "sg": [0] * len(ncond), "nearest_train": src, "d_nn": d,
                         "d_nn_train": [ref.get(int(N), np.nan) for N in ncond]})
    with h5py.File(TRAIN, "r") as f:
        meta["sg"] = f["sg"][:][src]
    meta["lat_residual"] = [l[1] for l in lat]
    df = pd.read_parquet(TRAIN_PQ, columns=["positions", "cell", "atomic_numbers", "material_id"])
    df = df[df["atomic_numbers"].apply(len) >= 2].reset_index(drop=True)
    df.iloc[src].reset_index(drop=True).to_parquet(out / "l3_gt.parquet")
    meta["material_id_nearest"] = df["material_id"].to_numpy()[src]
    meta.to_csv(out / "l3_rows.csv", index_label="row")
    for N in range(args.nmin, args.nmax + 1):
        np.save(out / f"l3_N{N:02d}.npy", meta.index[meta["N"] == N].to_numpy())
    # decoder-independent diagnostics, also for real test vectors (reference) of the same N range
    rng = np.random.default_rng(0)
    pick = rng.choice(np.flatnonzero(sel), min(len(x), int(sel.sum())), replace=False)
    with ProcessPoolExecutor(args.n_jobs) as ex:
        lat_te = list(ex.map(recover, xte[pick].astype(np.float64), chunksize=4))
    res_s = np.array([l[1] for l in lat], float)
    res_t = np.array([l[1] for l in lat_te], float)
    diag = {"samples": len(x), "no_cell": int(np.isnan(res_s).sum()), "lat_residual_median": float(np.nanmedian(res_s)),
            "test_ref_n": len(pick), "test_ref_no_cell": int(np.isnan(res_t).sum()),
            "test_ref_lat_residual_median": float(np.nanmedian(res_t)),
            "d_nn_median": float(np.median(d)), "d_nn_test_median_by_N": ref,
            "d_nn_ratio_median": float(np.median(d / meta["d_nn_train"].to_numpy())),
            "d_nn_below_1e-3": int((d < 1e-3).sum()),
            "d_nn_below_test_p05": int((d < np.quantile(dte, 0.05)).sum()),
            "test_d_nn_p05": float(np.quantile(dte, 0.05)), "block_ratio": block_ratio, "temp": args.temp, "ckpt_step": int(st["step"]), "ckpt_val_loss": st["val_loss"]}
    import json
    (out / "flow_diagnostics.json").write_text(json.dumps(diag, indent=1))
    print(json.dumps(diag, indent=1), flush=True)


def main():
    global TRAIN, VAL, TEST, TRAIN_PQ, CKPT
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("train")
    a.add_argument("--steps", type=int, default=60000)
    a.add_argument("--batch", type=int, default=2048)
    a.add_argument("--lr", type=float, default=3e-4)
    a.add_argument("--eval-every", type=int, default=2000)
    a.add_argument("--test", action="store_true", help="20k training / 4k validation rows")
    # 2026-12-03 (MP-20 flow tuning); defaults reproduce the original model and training
    a.add_argument("--width", type=int, default=1024)
    a.add_argument("--blocks", type=int, default=6)
    a.add_argument("--dropout", type=float, default=0.0)
    a.add_argument("--patience", type=int, default=0, help="stop after this many evaluations without improvement (0: off)")
    b = sp.add_parser("sample")
    b.add_argument("--ckpt", default="best.pt")
    b.add_argument("--per-n", type=int, default=60)
    b.add_argument("--nmin", type=int, default=2)
    b.add_argument("--nmax", type=int, default=12)
    b.add_argument("--steps", type=int, default=200)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--n-jobs", type=int, default=8)
    b.add_argument("--test", action="store_true", help="write to latent/l3/flowtest")
    b.add_argument("--temp", type=float, default=1.0, help="scale of the initial noise (1 = model distribution)")
    b.add_argument("--out-name", default=None, help="output directory under latent/l3/ (default flow)")
    for p in (a, b):  # other training data (v6 MP-20 stream); defaults are the Alex-MP-20 caches and flow/ckpt
        p.add_argument("--train-cache", type=Path, default=TRAIN)
        p.add_argument("--val-cache", type=Path, default=VAL)
        p.add_argument("--test-cache", type=Path, default=TEST)
        p.add_argument("--train-parquet", type=Path, default=TRAIN_PQ, help="sample: nominal labels (l3_gt.parquet)")
        p.add_argument("--ckpt-dir", type=Path, default=CKPT)
    args = ap.parse_args()
    TRAIN, VAL, TEST, TRAIN_PQ, CKPT = args.train_cache, args.val_cache, args.test_cache, args.train_parquet, args.ckpt_dir
    print(f"train cache {TRAIN}\nval cache {VAL}\ntest cache {TEST}\ntrain parquet {TRAIN_PQ}\nckpt dir {CKPT}", flush=True)
    train(args) if args.cmd == "train" else sample(args)


if __name__ == "__main__":
    main()

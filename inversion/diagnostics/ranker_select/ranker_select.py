"""Compare Wyckoff-ranker checkpoints by full-candidate ranking and fixed-K ranking.
Read-only on caches/checkpoints. Candidates come from the negative-sample caches
(all enumerated candidates per (N, SG) pair, capped at 50,000).
Data (caches, checkpoints, run outputs) are read from $XTALDIST_INV (default inversion/results/raw, which does
not hold them); XTALDIST_INV must point to the full run directory (xtaldist_inv). Code is imported from inversion/."""
import json, os, pickle, sys, time
from pathlib import Path
import h5py, numpy as np, torch

INV = Path(os.environ.get("XTALDIST_INV", Path(__file__).resolve().parents[2] / "results" / "raw"))
CODE = Path(__file__).resolve().parents[2]  # inversion/
sys.path[:0] = [str(CODE / "wyckoff"), str(CODE / "common"), str(CODE)]
from eval_wyckoff import load_model, score_candidates_batched  # noqa: E402

MB = Path("/path/to/xtaldist_workspace/manneback_xtaldist_inv/xtaldist_inv/cache")
SETS = {
    "k200": dict(cache=INV / "cache/{s}_full_mattervial_pca_d40_k200_klat200_compmattervial_v20261117_cache.h5",
                 neg=INV / "cache/wyckoff_neg_{s}_full_mattervial_pca_d40_k200_klat200_compmattervial_v20261117_cache_ma20_mc50000_to30.0_km256.pkl",
                 ckdir=INV / "wyckoff/checkpoints_wyckoff_ranker_v20261117"),
    "k50": dict(cache=INV / "common/cache/{s}_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5",
                neg=INV / "cache/wyckoff_neg_{s}_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache_ma20_mc50000_to30.0_km256.pkl",
                ckdir=INV / "wyckoff/checkpoints_wyckoff_ranker_k50"),
    "k200_kcurr": dict(cache=INV / "cache/{s}_full_mattervial_pca_d40_k200_klat200_compmattervial_v20261117_cache.h5",
                       neg=INV / "cache/wyckoff_neg_{s}_full_mattervial_pca_d40_k200_klat200_compmattervial_v20261117_cache_ma20_mc50000_to30.0_km256.pkl",
                       ckdir=INV / "wyckoff/checkpoints_wyckoff_ranker_v20261117_kcurr"),
    "k50_kcurr": dict(cache=INV / "common/cache/{s}_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5",
                      neg=INV / "cache/wyckoff_neg_{s}_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache_ma20_mc50000_to30.0_km256.pkl",
                      ckdir=INV / "wyckoff/checkpoints_wyckoff_ranker_k50_kcurr"),
    "july": dict(cache=INV / "cache/{s}_full_mattervial_pca_d40_k200_klat200_compmattervial_cache.h5",
                 neg=MB / "wyckoff_neg_{s}_full_mattervial_pca_d40_k200_klat200_compmattervial_cache_ma20_mc50000_to30.0_km256.pkl",
                 ckdir=INV / "wyckoff/checkpoints_wyckoff_ranker"),
}
CKPTS = {"k200": ["checkpoint_epoch_15", "best_model", "checkpoint_epoch_20", "checkpoint_epoch_30",
                  "checkpoint_epoch_45", "checkpoint_epoch_60", "last"],
         "k50": ["checkpoint_epoch_15", "best_model", "checkpoint_epoch_20", "checkpoint_epoch_30",
                 "checkpoint_epoch_45", "checkpoint_epoch_60", "last"],
         "k200_kcurr": ["best_model", "checkpoint_epoch_30", "checkpoint_epoch_60", "last"],
         "k50_kcurr": ["best_model", "checkpoint_epoch_30", "checkpoint_epoch_60", "last"],
         "july": ["best_model"]}
N_ROWS, KS = 2000, (16, 64, 256)


def rank_of_target(scores, target, subset=None):
    s = scores if subset is None else scores[subset]
    t = scores[target]
    return int((s > t).sum()) + 1


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["k200", "k50", "july"])
    ap.add_argument("--out", default="ranker_select.json")
    args = ap.parse_args()
    outp = Path(__file__).with_name(args.out)
    if args.out != "ranker_select.json" and outp.exists():
        raise FileExistsError(outp)
    dev = torch.device("cuda")
    out = {}
    for name, cfg in ((n, SETS[n]) for n in args.sets):
        for split in ("val", "test"):
            f = h5py.File(str(cfg["cache"]).format(s=split), "r")
            neg = pickle.load(open(str(cfg["neg"]).format(s=split), "rb"))
            lat = f["lattice_params"][:]
            ok = np.where(np.isfinite(lat).all(1))[0]
            rows = np.sort(np.random.default_rng(0).choice(ok, N_ROWS, replace=False))
            R = f["r_vector"][rows].astype(np.float32); L = lat[rows].astype(np.float32)
            cnt, sg = f["count"][rows], f["sg"][rows]
            for ck in CKPTS[name]:
                p = cfg["ckdir"] / f"{ck}.pt"
                if not p.exists():
                    continue
                model, conf = load_model(p, dev)
                epoch = torch.load(p, map_location="cpu", weights_only=False).get("epoch")
                ranks_full, ranks_k, ncand = [], {k: [] for k in KS}, []
                t0 = time.time()
                for j, row in enumerate(rows):
                    cands = neg["pair_candidates"][neg["pair_keys"][neg["sample_pair_id"][row]]]
                    target = int(neg["sample_target_idx"][row])
                    sc = score_candidates_batched(model, torch.from_numpy(R[j]), torch.from_numpy(L[j]),
                                                  int(cnt[j]), int(sg[j]), cands, dev).numpy()
                    ranks_full.append(rank_of_target(sc, target)); ncand.append(len(cands))
                    pool = neg["sample_neg_pool"][row]
                    for k in KS:
                        negs = pool[:k][pool[:k] >= 0]
                        ranks_k[k].append(rank_of_target(sc, target, np.concatenate([[target], negs])))
                rf = np.array(ranks_full)
                res = {"epoch": epoch, "n": len(rf), "mean_candidates": float(np.mean(ncand)),
                       "full_top1": float((rf == 1).mean()), "full_top5": float((rf <= 5).mean()),
                       "full_top10": float((rf <= 10).mean()), "full_mrr": float((1 / rf).mean()),
                       "full_median_rank": float(np.median(rf)),
                       **{f"K{k}_top1": float((np.array(ranks_k[k]) == 1).mean()) for k in KS},
                       "seconds": time.time() - t0}
                out[f"{name}/{split}/{ck}"] = res
                print(f"{name:4s} {split:4s} {ck:20s} ep{epoch:>3} full top1 {res['full_top1']:.3f} top5 {res['full_top5']:.3f} "
                      f"MRR {res['full_mrr']:.3f} | K16 {res['K16_top1']:.3f} K64 {res['K64_top1']:.3f} K256 {res['K256_top1']:.3f}", flush=True)
                outp.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

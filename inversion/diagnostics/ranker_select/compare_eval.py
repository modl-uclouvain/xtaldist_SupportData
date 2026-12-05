"""Same rows, same checkpoint, K=128: trainer's validation path vs ranker_select scoring path.
Data (caches, checkpoints, run outputs) are read from $XTALDIST_INV (default inversion/results/raw, which does
not hold them); XTALDIST_INV must point to the full run directory (xtaldist_inv). Code is imported from inversion/."""
import os, pickle, sys
from pathlib import Path
import h5py, numpy as np, torch
INV = Path(os.environ.get("XTALDIST_INV", Path(__file__).resolve().parents[2] / "results" / "raw"))
CODE = Path(__file__).resolve().parents[2]  # inversion/
sys.path[:0] = [str(CODE / "wyckoff"), str(CODE / "common"), str(CODE)]
import train_wyckoff_ranker as T
from eval_wyckoff import load_model, score_candidates_batched
from wyckoff_ranker import WyckoffRanker

dev = torch.device("cuda")
cache = INV / "cache/val_full_mattervial_pca_d40_k200_klat200_compmattervial_v20261117_cache.h5"
negp = INV / "cache/wyckoff_neg_val_full_mattervial_pca_d40_k200_klat200_compmattervial_v20261117_cache_ma20_mc50000_to30.0_km256.pkl"
ck = INV / "wyckoff/checkpoints_wyckoff_ranker_v20261117/best_model.pt"
K = 128
ds = T.WyckoffNegativeSamplingDataset(cache, k=200, k_lat=200, max_atoms=20, comp_dim=832, max_candidates=50000,
                                      timeout=30.0, limit=None, wyckoff_cache_dir=INV / "cache", k_max=256,
                                      k_negatives=K, seed=42)
rows = np.sort(np.random.default_rng(0).choice(ds.indices, 2000, replace=False))
pos = {int(r): i for i, r in enumerate(ds.indices)}
sub = torch.utils.data.Subset(ds, [pos[int(r)] for r in rows])
loader = torch.utils.data.DataLoader(sub, batch_size=32, shuffle=False, num_workers=2, collate_fn=T.collate_negatives)
model, conf = load_model(ck, dev)
with torch.no_grad():
    m = T.run_epoch(model, loader, None, None, dev, False, False)
print("trainer path   (run_epoch, fp32):", {k: round(v, 4) for k, v in m.items()})
with torch.no_grad():
    m2 = T.run_epoch(model, loader, None, None, dev, False, True)
print("trainer path   (run_epoch, amp):", {k: round(v, 4) for k, v in m2.items()})

neg = pickle.load(open(negp, "rb")); f = h5py.File(cache, "r")
top1 = []; mism = 0
for j, row in enumerate(rows):
    item = ds[pos[int(row)]]
    cands = neg["pair_candidates"][neg["pair_keys"][neg["sample_pair_id"][row]]]
    target = int(neg["sample_target_idx"][row])
    pool = neg["sample_neg_pool"][row]; negs = pool[:K][pool[:K] >= 0]
    sub_c = cands[np.concatenate([[target], negs])]
    if not np.array_equal(sub_c.astype(np.float32), item["candidates"].numpy()): mism += 1
    sc = score_candidates_batched(model, torch.from_numpy(f["r_vector"][row].astype(np.float32)),
                                  torch.from_numpy(f["lattice_params"][row].astype(np.float32)),
                                  int(f["count"][row]), int(f["sg"][row]), sub_c, dev).numpy()
    top1.append(int((sc[1:] > sc[0]).sum()) == 0)
print(f"ranker_select path (score_candidates_batched): K{K} top1 {np.mean(top1):.4f}; candidate sets differing from the dataset's: {mism}/{len(rows)}")

"""T3 oracle step 1 (GPU): transport matrix of the TRUE Wyckoff candidate for the 450 generated crystals.

Copy of heldout/oracle/t1_transport.py adapted to the T3 cache (t3_generated/data/t3_cache.h5) and row table
(t3_rows.csv). The true candidate is (true N, true space group, true Wyckoff histogram); its species assignment
comes from the decoder's transport model with the decoder's inputs (R_ext, recovered primitive cell, composition
recovered from R_ext at the true N). Rows whose cell is not recovered from R_ext (lattice_params NaN, 34 rows) are
skipped: the decoder has no lattice input for them and does not run them. Output: transport_true.pkl {row: {...}}.

Run (orb_env, GPU): python t3o_transport.py [--device cuda]
"""
import argparse
import pickle
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
T3 = HERE.parent
INV = HERE.parents[1]
sys.path[:0] = [str(INV), str(INV / "common"), str(INV / "wyckoff"), str(INV / "transport")]
CACHE = T3 / "data" / "t3_cache.h5"
CKPT = INV / "transport" / "checkpoints_transport_k50" / "best_model.pt"
K, KLAT, COMP_DIM = 50, 50, 30
COMP_SLICE = slice(1 + 2 * K + 1 + KLAT, 1 + 2 * K + 1 + KLAT + COMP_DIM)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(HERE / "transport_true.pkl"))
    ap.add_argument("--cache", help="2026-12-09: cache with the lattice-recovery rerun cells (default CACHE)")
    args = ap.parse_args()
    from eval_pipeline import load_transport_model, phase3_transport, ELEMENT_LIST
    from alexandria_dataset import load_element_embeddings
    from composition_recovery import CompositionRecovery

    model, _ = load_transport_model(CKPT, args.device)
    _, comp_dict = load_element_embeddings(None, pca_dim=None, embedding="mattervial_nmf")
    crec = CompositionRecovery(comp_dict, ELEMENT_LIST[:89])
    rows = pd.read_csv(T3 / "data" / "t3_rows.csv")
    out, skipped = {}, 0
    with h5py.File(args.cache or CACHE, "r") as f:
        for row, n in zip(rows["row"], rows["N"].astype(int)):
            r_vec = f["r_vector"][row].astype(np.float32)
            lat = f["lattice_params"][row].astype(np.float32)
            if not np.isfinite(lat).all():
                skipped += 1
                continue
            sg, true_n = int(f["sg"][row]), int(f["count"][row])
            w = np.rint(f["wyckoff_hist"][row]).astype(np.int32)
            comp_label = np.rint(f["composition_histogram"][row])
            assert true_n == n
            comp = crec.counts(r_vec[COMP_SLICE].astype(np.float64), true_n)
            cand = {"n": true_n, "sg": sg, "wyckoff_hist": w}
            t = phase3_transport(model, torch.from_numpy(r_vec).unsqueeze(0).to(args.device),
                                 torch.from_numpy(lat).unsqueeze(0).to(args.device),
                                 torch.from_numpy(np.asarray(comp, np.float32)).unsqueeze(0).to(args.device),
                                 [cand], args.device)[0]
            out[int(row)] = {"n": true_n, "sg": sg, "wyckoff_hist": w, "comp": np.asarray(comp),
                             "comp_equals_label": bool(np.array_equal(np.rint(comp), comp_label)),
                             "transport_matrix": t["transport_matrix"]}
    pickle.dump(out, open(args.out, "wb"))
    print(f"{len(out)} rows (skipped {skipped} without recovered cell); composition = label for "
          f"{sum(v['comp_equals_label'] for v in out.values())}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
E5 Task 3d: Coherence-optimized linear projection for composition recovery.

Optimize a linear map W (D, k) that minimises the mutual coherence of the
compressed embedding matrix M = E @ W:

    coherence(M) = max_{i != j}  |<m_i, m_j>| / (||m_i|| ||m_j||)

This is the exact criterion for NNLS recoverability in compressed sensing:
the more incoherent the columns, the better sparse non-negative vectors
(count compositions) can be recovered from their projections.

Unlike PCA (max variance) or PLS (max count covariance), this objective
directly targets the worst-case element pair, which is what limits recovery
at low k.

Optimization: Adam on a log-sum-exp smoothed coherence objective.
W is initialised from PCA components (good starting point), then refined.

Evaluation: NNLS recovery on a held-out test set of compositions.

Outputs:
  - coherence_projection_{embedding}_k{k}.npz: W (D, k), metrics
  - task3d_coherence.csv: evaluation results

Usage:
    python train_supervised_map.py [--k 15] [--embedding mattervial]
           [--epochs 500] [--lr 0.01] [--seed 42]
           [--checkpoint-dir ../results/]
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import nnls

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent.parent.parent.parent / "xtaldist-dev" / "src"
sys.path.insert(0, str(_SRC))
sys.path.insert(0, str(_HERE.parent.parent.parent))

from xtaldist.embeddings import Embedding, load_embeddings  # noqa: E402
from common.data_loading import ELEMENT_LIST, ELEMENT_TO_IDX  # noqa: E402

logger = logging.getLogger("task3d")


def build_embedding_matrix(emb_dict: dict[str, np.ndarray]) -> np.ndarray:
    dim = next(iter(emb_dict.values())).shape[0]
    mat = np.zeros((len(ELEMENT_LIST), dim), dtype=np.float64)
    for elem, vec in emb_dict.items():
        if elem in ELEMENT_TO_IDX:
            mat[ELEMENT_TO_IDX[elem]] = vec
    return mat


def coherence_loss(M: torch.Tensor, temperature: float = 20.0) -> torch.Tensor:
    """Log-sum-exp smoothed mutual coherence of M (n, k).

    coherence = max_{i!=j} |cos(m_i, m_j)|
    loss = (1/t) * log( sum_{i!=j} exp(t * |cos_ij|) )
    """
    # Normalise rows
    M_norm = M / (M.norm(dim=1, keepdim=True) + 1e-12)
    # Cosine similarity matrix
    S = M_norm @ M_norm.T  # (n, n)
    # Zero out diagonal
    n = S.shape[0]
    mask = ~torch.eye(n, dtype=torch.bool, device=S.device)
    S_off = S[mask].abs()  # (n*(n-1),)
    # Log-sum-exp smoothing of max
    return torch.logsumexp(temperature * S_off, dim=0) / temperature


def optimize_coherence(
    E: np.ndarray,
    k: int,
    epochs: int = 500,
    lr: float = 0.01,
    seed: int = 42,
    temperature: float = 20.0,
    verbose_every: int = 100,
) -> tuple[np.ndarray, float, list[float]]:
    """Optimize W (D, k) to minimise mutual coherence of E @ W.

    Initialised from PCA components (good starting point for low coherence).

    Returns
    -------
    W : (D, k) optimized projection matrix
    final_coherence : float
    loss_history : list of float
    """
    torch.manual_seed(seed)
    D = E.shape[1]
    E_t = torch.tensor(E, dtype=torch.float64)

    # Initialise from PCA
    from sklearn.decomposition import PCA
    pca = PCA(n_components=k, random_state=seed)
    pca.fit(E)
    W_init = pca.components_.T  # (D, k)

    W = torch.tensor(W_init, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([W], lr=lr)

    loss_history = []
    for epoch in range(epochs):
        optimizer.zero_grad()
        M = E_t @ W  # (89, k)
        loss = coherence_loss(M, temperature)
        loss.backward()
        optimizer.step()
        loss_val = float(loss.item())
        loss_history.append(loss_val)

        if verbose_every and (epoch + 1) % verbose_every == 0:
            # Also track true max coherence
            with torch.no_grad():
                Mn = M / (M.norm(dim=1, keepdim=True) + 1e-12)
                S = (Mn @ Mn.T).abs()
                S.fill_diagonal_(0)
                true_coh = float(S.max())
            logger.info(f"  epoch {epoch+1}/{epochs}: "
                        f"loss={loss_val:.4f} true_coherence={true_coh:.4f}")

    W_np = W.detach().numpy()

    # Final coherence
    M = E @ W_np
    Mn = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
    S = np.abs(Mn @ Mn.T)
    np.fill_diagonal(S, 0)
    final_coh = float(S.max())

    return W_np, final_coh, loss_history


def main():
    parser = argparse.ArgumentParser(description="E5 Task 3d: coherence-optimized projection")
    parser.add_argument("--k", type=int, default=15, help="Target dimension")
    parser.add_argument("--embedding", type=str, default="mattervial",
                        choices=["mattervial", "substitution"])
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--temperature", type=float, default=20.0,
                        help="Log-sum-exp temperature (higher = closer to true max)")
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-dir", type=str, default="../results")
    parser.add_argument("--synthetic-path", type=str,
                        default="../results/synthetic_formulas.npz")
    parser.add_argument("--real-path", type=str,
                        default="../results/real_compositions.npz")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    csv_path = ckpt_dir / "task3d_coherence.csv"

    # --- Load embeddings ---
    logger.info(f"Loading {args.embedding} embeddings (full-d) ...")
    if args.embedding == "mattervial":
        emb_dict = load_embeddings(Embedding.MATTERVIAL)
    else:
        emb_dict = load_embeddings(Embedding.SUBSTITUTION)
    emb_matrix = build_embedding_matrix(emb_dict)  # (89, D)
    D = emb_matrix.shape[1]
    logger.info(f"  Embedding dim: {D}")

    # --- Baseline coherences ---
    def matrix_coherence(M):
        Mn = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-12)
        S = np.abs(Mn @ Mn.T)
        np.fill_diagonal(S, 0)
        return float(S.max())

    logger.info(f"  Full-d coherence: {matrix_coherence(emb_matrix):.4f}")

    from xtaldist.embeddings import Embedding as Emb
    from sklearn.decomposition import PCA

    pca = PCA(n_components=args.k, random_state=args.seed)
    E_pca = pca.fit_transform(emb_matrix)
    logger.info(f"  PCA-{args.k} coherence: {matrix_coherence(E_pca):.4f}")

    # --- Optimize ---
    logger.info(f"Optimizing coherence for k={args.k} "
                f"({args.epochs} epochs, lr={args.lr}, T={args.temperature}) ...")
    t0 = time.time()
    W, final_coh, loss_hist = optimize_coherence(
        emb_matrix, args.k,
        epochs=args.epochs, lr=args.lr, seed=args.seed,
        temperature=args.temperature,
    )
    logger.info(f"  Optimized coherence: {final_coh:.4f} "
                f"(vs PCA {matrix_coherence(E_pca):.4f}) [{time.time()-t0:.1f}s]")

    # --- Compressed embedding matrix ---
    M_compressed = emb_matrix @ W  # (89, k)

    # --- Load compositions for evaluation ---
    logger.info("Loading compositions for evaluation ...")
    syn_data = np.load(args.synthetic_path, allow_pickle=True)
    syn_counts = syn_data["count_vectors"]
    syn_types = syn_data["formula_type"]

    real_data = np.load(args.real_path, allow_pickle=True)
    real_counts = real_data["count_vectors"]

    if len(real_counts) > 20000:
        idx = np.random.default_rng(args.seed).choice(
            len(real_counts), 20000, replace=False)
        real_counts = real_counts[idx]

    all_counts = np.vstack([syn_counts, real_counts])
    all_sources = np.array(["synthetic"] * len(syn_counts)
                           + ["real"] * len(real_counts))
    all_ftypes = np.concatenate([syn_types,
                                 np.array(["real"] * len(real_counts))])

    # Train/test split
    rng = np.random.default_rng(args.seed)
    n_total = len(all_counts)
    n_train = int(n_total * args.train_fraction)
    perm = rng.permutation(n_total)
    test_idx = perm[n_train:]
    test_counts = all_counts[test_idx]
    test_sources = all_sources[test_idx]
    test_ftypes = all_ftypes[test_idx]
    logger.info(f"  Test set: {len(test_counts)} compositions")

    # --- NNLS recovery from compressed embeddings ---
    logger.info("Running NNLS recovery ...")
    t0 = time.time()
    test_desc = test_counts @ M_compressed  # (n_test, k)
    E_T = M_compressed.T  # (k, 89)

    Y_pred = np.zeros_like(test_counts)
    n_elem = E_T.shape[1]
    max_iter = max(3 * n_elem, 10000)
    for i in range(len(test_desc)):
        Y_pred[i], _ = nnls(E_T, test_desc[i], maxiter=max_iter)
    logger.info(f"  NNLS done in {time.time()-t0:.1f}s")

    # --- Evaluate ---
    results = []
    for source_label, mask in [
        ("synthetic", test_sources == "synthetic"),
        ("real", test_sources == "real"),
        ("all", np.ones(len(test_counts), dtype=bool)),
    ]:
        if mask.sum() == 0:
            continue
        sub_errors = np.max(np.abs(test_counts[mask] - Y_pred[mask]), axis=1)
        sub_exact = float(np.mean(sub_errors < 0.5))

        row = {
            "embedding": args.embedding,
            "k": args.k,
            "method": "coherence",
            "subset": source_label,
            "n_samples": int(mask.sum()),
            "exact_recovery_rate": sub_exact,
            "mean_max_abs_error": float(np.mean(sub_errors)),
            "median_max_abs_error": float(np.median(sub_errors)),
            "mse": float(np.mean((test_counts[mask] - Y_pred[mask]) ** 2)),
            "coherence": final_coh,
            "pca_coherence": matrix_coherence(E_pca),
        }
        results.append(row)
        logger.info(f"  {source_label}: exact={sub_exact:.4f} "
                     f"mean_err={row['mean_max_abs_error']:.4f} "
                     f"(n={mask.sum()})")

    # Per formula-type breakdown
    for ftype in ["binary", "ternary", "quaternary", "pentanary", "senary"]:
        mask = (test_sources == "synthetic") & (test_ftypes == ftype)
        if mask.sum() == 0:
            continue
        sub_errors = np.max(np.abs(test_counts[mask] - Y_pred[mask]), axis=1)
        sub_exact = float(np.mean(sub_errors < 0.5))
        row = {
            "embedding": args.embedding,
            "k": args.k,
            "method": "coherence",
            "subset": ftype,
            "n_samples": int(mask.sum()),
            "exact_recovery_rate": sub_exact,
            "mean_max_abs_error": float(np.mean(sub_errors)),
            "median_max_abs_error": float(np.median(sub_errors)),
            "mse": float(np.mean((test_counts[mask] - Y_pred[mask]) ** 2)),
            "coherence": final_coh,
            "pca_coherence": matrix_coherence(E_pca),
        }
        results.append(row)
        logger.info(f"    {ftype}: exact={sub_exact:.4f} (n={mask.sum()})")

    # --- Save ---
    proj_path = ckpt_dir / f"coherence_projection_{args.embedding}_k{args.k}.npz"
    np.savez(proj_path,
             W=W,                             # (D, k) projection
             M_compressed=M_compressed,       # (89, k) compressed embeddings
             coherence=final_coh,
             pca_coherence=matrix_coherence(E_pca),
             loss_history=np.array(loss_hist),
             embedding_dim=D,
             k=args.k,
             embedding_type=args.embedding)
    logger.info(f"Saved projection to {proj_path}")

    df = pd.DataFrame(results)
    # Append to existing CSV if resuming
    if csv_path.exists():
        existing = pd.read_csv(csv_path)
        df = pd.concat([existing, df], ignore_index=True)
    df.to_csv(csv_path, index=False)
    logger.info(f"Results saved to {csv_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Quick test: compare FISTA vectorized NNLS vs scipy.nnls on a small sample."""

import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent.parent.parent.parent / "xtaldist-dev" / "src"
sys.path.insert(0, str(_SRC))
sys.path.insert(0, str(_HERE.parent.parent.parent))

from xtaldist.embeddings import Embedding, load_embeddings  # noqa: E402
from common.data_loading import ELEMENT_LIST, ELEMENT_TO_IDX  # noqa: E402


def build_embedding_matrix(emb_dict):
    dim = next(iter(emb_dict.values())).shape[0]
    mat = np.zeros((len(ELEMENT_LIST), dim), dtype=np.float64)
    for elem, vec in emb_dict.items():
        if elem in ELEMENT_TO_IDX:
            mat[ELEMENT_TO_IDX[elem]] = vec
    return mat


def recover_counts_fista(c, emb_matrix, n_jobs=1):
    """Parallel NNLS using joblib processes."""
    from joblib import Parallel, delayed
    n = c.shape[0]
    n_elem = emb_matrix.shape[0]
    E_T = emb_matrix.T
    max_iter = max(3 * n_elem, 10000)

    def solve_one(i):
        sol, _ = nnls(E_T, c[i], maxiter=max_iter)
        return sol

    results = Parallel(n_jobs=n_jobs, prefer="processes")(
        delayed(solve_one)(i) for i in range(n)
    )
    return np.array(results)


def recover_counts_scipy(c, emb_matrix):
    n = c.shape[0]
    n_elem = emb_matrix.shape[0]
    E_T = emb_matrix.T
    max_iter = max(3 * n_elem, 10000)
    recovered = np.zeros((n, n_elem), dtype=np.float64)
    for i in range(n):
        recovered[i], _ = nnls(E_T, c[i], maxiter=max_iter)
    return recovered


# Load test data
real_data = np.load(
    _HERE.parent / "results" / "real_compositions.npz", allow_pickle=True
)
real_counts = real_data["count_vectors"]
print(f"Loaded {len(real_counts)} real compositions")

# Test with substitution PCA-15
emb_dict = load_embeddings(Embedding.SUBSTITUTION_PCA, pca_dim=15)
emb_matrix = build_embedding_matrix(emb_dict)
print(f"Embedding matrix: {emb_matrix.shape}")

# Test on 500 samples first
n_test = 500
c = real_counts[:n_test] @ emb_matrix
true_counts = real_counts[:n_test]

print(f"\n--- Comparing on {n_test} samples ---")
t0 = time.time()
rec_scipy = recover_counts_scipy(c, emb_matrix)
t_scipy = time.time() - t0

t0 = time.time()
rec_fista = recover_counts_fista(c, emb_matrix, n_jobs=4)
t_fista = time.time() - t0

# Compare
err_scipy = np.max(np.abs(true_counts - rec_scipy), axis=1)
err_fista = np.max(np.abs(true_counts - rec_fista), axis=1)
exact_scipy = np.mean(err_scipy < 0.5)
exact_fista = np.mean(err_fista < 0.5)

print(f"scipy.nnls:  exact={exact_scipy:.4f}  time={t_scipy:.2f}s")
print(f"Parallel:    exact={exact_fista:.4f}  time={t_fista:.4f}s")
print(f"Max diff between solutions: {np.max(np.abs(rec_scipy - rec_fista)):.6f}")

# Scale test: 5000 samples, 16 and 32 workers
for n_test, n_jobs in [(5000, 16), (5000, 32)]:
    c = real_counts[:n_test] @ emb_matrix
    true_counts = real_counts[:n_test]
    t0 = time.time()
    rec = recover_counts_fista(c, emb_matrix, n_jobs=n_jobs)
    t_par = time.time() - t0
    err = np.max(np.abs(true_counts - rec), axis=1)
    exact = np.mean(err < 0.5)
    print(f"\n--- {n_test} samples, {n_jobs} workers ---")
    print(f"Parallel:  exact={exact:.4f}  time={t_par:.2f}s")

# Serial baseline on 5000
n_test = 5000
c = real_counts[:n_test] @ emb_matrix
true_counts = real_counts[:n_test]
t0 = time.time()
rec = recover_counts_scipy(c, emb_matrix)
t_ser = time.time() - t0
err = np.max(np.abs(true_counts - rec), axis=1)
exact = np.mean(err < 0.5)
print(f"\n--- {n_test} samples, serial ---")
print(f"Serial:    exact={exact:.4f}  time={t_ser:.2f}s")

"""Regression check for the additive GM_ELEMENT_SPACE entry in xtaldist.embeddings.

Featurises the first 20 MP-20 test structures (n13 test set) with the MatterVial-832,
MatterVial PCA-15 and Pettifor embeddings (R descriptor, k=50, lambda=0.5, lc scale, as F0-F2
of b15) plus the R_ext vector, and writes the element dictionaries and feature rows to an npz.
Run once before and once after editing embeddings.py, then compare the two files with
--compare. Identical output (bitwise) is the pass criterion.

Usage
  python embedding_regression.py snapshot OUT.npz
  python embedding_regression.py compare BEFORE.npz AFTER.npz
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / "novelty_distance"))


def snapshot(out):
    from ndutils import rfeatures as rf
    from ndutils.paths import DATA_DIR
    from xtaldist import structure_to_rext
    from xtaldist.embeddings import Embedding, load_embeddings
    S = pickle.load(open(DATA_DIR / "n13_full" / "sets" / "test.pkl", "rb"))["structures"][:20]
    embs = {"mattervial": load_embeddings(Embedding.MATTERVIAL),
            "pca15": load_embeddings(Embedding.MATTERVIAL_PCA, pca_dim=15),
            "pettifor": load_embeddings(Embedding.PETTIFOR)}
    arrays = {}
    for name, emb in embs.items():
        syms = sorted(emb)
        arrays[f"dict_{name}_symbols"] = np.array(syms)
        arrays[f"dict_{name}"] = np.stack([emb[s] for s in syms])
        arrays[f"rows_{name}"] = np.stack([
            rf.f_r_vector(rf.r_descriptor(s, emb, k=50, w_chem=0.5, scale="lc")) for s in S])
    arrays["rows_rext"] = np.stack([
        np.asarray(structure_to_rext(s, k=40, with_metadata=False).vector(), float) for s in S])
    np.savez(out, **arrays)
    print(f"wrote {out}: " + ", ".join(f"{k} {v.shape}" for k, v in arrays.items()))


def compare(a, b):
    A, B = np.load(a), np.load(b)
    bad = []
    for k in A.files:
        same = A[k].shape == B[k].shape and np.array_equal(A[k], B[k])
        print(f"{k:28s} {'identical' if same else 'DIFFERENT'}")
        if not same:
            bad.append(k)
    if set(A.files) != set(B.files):
        bad.append("keys")
    print("PASS" if not bad else f"FAIL {bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    if sys.argv[1] == "snapshot":
        snapshot(sys.argv[2])
    else:
        compare(sys.argv[2], sys.argv[3])

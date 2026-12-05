"""
Low-dimensional projection of crystal structures via their AMD distance matrix.

Two entry points:

  project(structures, ...)
      Computes AMD vectors internally, then projects.  One-stop call.

  project_from_matrix(D, amds, ...)
      Works from a precomputed distance matrix (and optionally AMD vectors).
      Use this when you already have D from distance_matrix().

Methods
-------
mds   SMACOF MDS on the distance matrix.  Minimises stress directly without
      assuming the distances are Euclidean — the right choice for L∞ AMD.
pca   PCA on the AMD vectors.  Fast and axis-aligned, but ignores the
      non-Euclidean nature of the metric.
tsne  t-SNE on the distance matrix.  Good for cluster visualisation on larger
      sets (n ≳ 30); less meaningful for very small sets.
umap  UMAP on the distance matrix.  Requires `pip install umap-learn`.
      Best for large sets (n ≳ 50) where global structure matters.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pymatgen.core import Structure

from .amd import compute_amd, shape_distance
from .augmented import build_augmented
from .embeddings import Embedding, load_embeddings
from .io import standardize, structure_site_embeddings

_METHODS = ("mds", "pca", "tsne", "umap")


def project(
    structures: list[Structure],
    *,
    n_components: int = 2,
    method: str = "mds",
    embedding: Embedding = Embedding.SUBSTITUTION,
    w_chem: float = 0.5,
    mu: float = 1.0,
    k: int = 100,
    norm: str = "l2",
    standardize_cells: bool = True,
    random_state: int = 42,
    **method_kwargs: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Project a list of structures into a low-dimensional space.

    Parameters
    ----------
    structures       : list of pymatgen Structure objects
    n_components     : target dimensionality (2 or 3)
    method           : "mds" | "pca" | "tsne" | "umap"
    embedding        : elemental embedding to use
    w_chem           : chemical weight λ ∈ [0, 1]; 0 → pure spatial, 1 → pure chemical
    mu               : length-scale weight μ ≥ 0 (μ=0 → scale-free); units Å⁻²
    k                : number of AMD neighbours
    norm             : "l2" (default) or "linf" for the shape term
    standardize_cells: reduce to primitive standard cell before computing AMD
    random_state     : seed for stochastic methods (mds, tsne, umap)
    **method_kwargs  : passed through to the underlying sklearn / umap call

    Returns
    -------
    coords : (n, n_components) projected coordinates
    D      : (n, n) pairwise scale-aware distance matrix D_{λ,μ}
    feats  : (n, k+1) feature vectors [√μ·a0, shape] used for PCA
    """
    emb_dict = load_embeddings(embedding)

    structs = [standardize(s) if standardize_cells else s for s in structures]

    a0s: list[float] = []
    shapes: list[np.ndarray] = []
    for s in structs:
        site_emb = structure_site_embeddings(s, emb_dict)
        aug_geom = build_augmented(s.cart_coords, site_emb, 0.0)
        a0 = float(compute_amd(s, aug_geom, 1, w_chem=0.0)[0])
        aug = build_augmented(s.cart_coords, site_emb, w_chem)
        amd = compute_amd(s, aug, k, w_chem=w_chem)
        a0s.append(a0)
        shapes.append(amd / a0)

    shapes = np.stack(shapes)
    # Feature vectors for PCA: [√μ·a0, shape], so Euclidean distance in feature
    # space equals the scale-aware distance D_{λ,μ} (for norm="l2").
    feats = np.column_stack([np.sqrt(mu) * np.array(a0s), shapes])

    n = len(structs)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            shape_term = shape_distance(shapes[i], shapes[j], norm=norm)
            d = float(np.sqrt(mu * (a0s[i] - a0s[j]) ** 2 + shape_term ** 2))
            D[i, j] = D[j, i] = d

    coords = project_from_matrix(
        D, feats,
        n_components=n_components,
        method=method,
        random_state=random_state,
        **method_kwargs,
    )
    return coords, D, feats


def project_from_matrix(
    D: np.ndarray,
    amds: np.ndarray | None = None,
    *,
    n_components: int = 2,
    method: str = "mds",
    random_state: int = 42,
    **method_kwargs: Any,
) -> np.ndarray:
    """
    Project a precomputed distance matrix into a low-dimensional space.

    Parameters
    ----------
    D            : (n, n) symmetric distance matrix
    amds         : (n, k) AMD vectors — required only for method="pca"
    n_components : target dimensionality (2 or 3)
    method       : "mds" | "pca" | "tsne" | "umap"
    random_state : seed for stochastic methods
    **method_kwargs : passed to the underlying estimator

    Returns
    -------
    coords : (n, n_components) array of projected coordinates
    """
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}")

    if method == "mds":
        return _mds(D, n_components, random_state, **method_kwargs)
    if method == "pca":
        if amds is None:
            raise ValueError("method='pca' requires the amds array")
        return _pca(amds, n_components, **method_kwargs)
    if method == "tsne":
        return _tsne(D, n_components, random_state, **method_kwargs)
    if method == "umap":
        return _umap(D, n_components, random_state, **method_kwargs)


def _mds(D: np.ndarray, n_components: int, random_state: int, **kw) -> np.ndarray:
    from sklearn.manifold import MDS
    from sklearn import __version__ as _skv
    from packaging.version import Version

    # sklearn ≥ 1.10 renames dissimilarity → metric; init default changed too
    if Version(_skv) >= Version("1.10"):
        dissimilarity_key = "metric"
    else:
        dissimilarity_key = "dissimilarity"

    defaults = dict(max_iter=1000, n_init=4, init="random", normalized_stress="auto")
    defaults.update(kw)
    mds = MDS(
        n_components=n_components,
        random_state=random_state,
        **{dissimilarity_key: "precomputed"},
        **defaults,
    )
    return mds.fit_transform(D)


def _pca(amds: np.ndarray, n_components: int, **kw) -> np.ndarray:
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    # Standardise so that all AMD components contribute equally
    X = StandardScaler().fit_transform(amds)
    return PCA(n_components=n_components, **kw).fit_transform(X)


def _tsne(D: np.ndarray, n_components: int, random_state: int, **kw) -> np.ndarray:
    from sklearn.manifold import TSNE

    # t-SNE perplexity must be < n; use a safe default
    n = D.shape[0]
    defaults = dict(perplexity=min(5, n - 1), max_iter=1000)
    defaults.update(kw)
    tsne = TSNE(
        n_components=n_components,
        metric="precomputed",
        random_state=random_state,
        **defaults,
    )
    return tsne.fit_transform(D)


def _umap(D: np.ndarray, n_components: int, random_state: int, **kw) -> np.ndarray:
    try:
        import umap
    except ImportError as exc:
        raise ImportError(
            "method='umap' requires umap-learn: pip install umap-learn"
        ) from exc

    defaults = dict(n_neighbors=min(15, D.shape[0] - 1), min_dist=0.1)
    defaults.update(kw)
    reducer = umap.UMAP(
        n_components=n_components,
        metric="precomputed",
        random_state=random_state,
        **defaults,
    )
    return reducer.fit_transform(D)

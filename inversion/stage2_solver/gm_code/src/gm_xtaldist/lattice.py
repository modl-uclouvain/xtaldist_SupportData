"""
Bare-lattice descriptors and spglib-free primitive-lattice recovery.

These are pure-numpy geometric utilities operating directly on a cell matrix
(rows are lattice vectors), independent of the augmented-space AMD machinery in
``amd`` / ``augmented``:

  * ``lattice_amd``            : the harmonic series d, 2d, 3d, ... of sorted
                                 lattice-vector lengths (AMD of a single-atom
                                 crystal in the given cell).
  * ``reciprocal_amd`` / ``d_hkl_*`` : the reciprocal-lattice dual and the
                                 lattice-plane spacings (XRD convention).
  * ``primitive_lattice``      : recover the primitive lattice of a (possibly
                                 super-) cell using only linear algebra and a
                                 well-conditioned coincidence tolerance -- no
                                 symmetry detection / spglib thresholds.
  * ``lattice_amd_primitive``  : supercell-safe lattice AMD (recover primitive
                                 cell first, then take its lattice AMD).
"""

from __future__ import annotations

import itertools
from typing import Optional, Sequence

import numpy as np


# ----------------------------------------------------------------------
# Bare-lattice AMD (harmonic series of lattice-vector lengths)
# ----------------------------------------------------------------------

def _shortest_lattice_lengths(cell: np.ndarray, k: int) -> np.ndarray:
    """Sorted lengths of the k shortest nonzero lattice vectors of ``cell``.

    Expands integer image shells until the k-th length is stable between two
    consecutive shells (guaranteeing convergence)."""
    cell = np.asarray(cell, float)
    n_shell = 2
    prev = None
    while True:
        rng = np.arange(-n_shell, n_shell + 1)
        combos = np.array(np.meshgrid(rng, rng, rng)).T.reshape(-1, 3)
        vecs = combos @ cell
        d = np.sqrt(np.sum(vecs ** 2, axis=1))
        d = d[d > 1e-10]  # remove the zero vector
        d.sort()
        if len(d) >= k:
            row = d[:k]
            if prev is not None and np.allclose(row, prev):
                return row
            prev = row
        n_shell += 1
        if n_shell > 30:
            raise RuntimeError("Lattice-vector search did not converge; "
                               "reduce k or check the cell.")


def lattice_amd(cell: np.ndarray, k: int = 100) -> np.ndarray:
    """AMD of the bare lattice: sorted lengths of the k shortest nonzero
    lattice vectors. Contains the harmonic series d, 2d, 3d, ... for each
    primitive direction. Equivalently, the AMD of a crystal with a single
    atom at the origin of this cell."""
    return _shortest_lattice_lengths(cell, k)


def reciprocal_cell(cell: np.ndarray) -> np.ndarray:
    """Reciprocal cell (rows are the reciprocal lattice vectors a*, b*, c*),
    using the crystallographic 2*pi convention."""
    return 2 * np.pi * np.linalg.inv(np.asarray(cell, float)).T


def reciprocal_amd(cell: np.ndarray, k: int = 50) -> np.ndarray:
    """AMD of the *reciprocal* lattice: sorted lengths |g| of the k
    shortest nonzero reciprocal lattice vectors g = h a* + k b* + l c*.

    This is the exact dual of ``lattice_amd`` and is a genuine AMD object,
    so all AMD-based tooling (distances, harmonic detection) applies to it
    identically. The lattice-plane spacings are the simple transform
    d_hkl = 2*pi / |g| (see ``d_hkl_from_reciprocal_amd``)."""
    return lattice_amd(reciprocal_cell(cell), k=k)


def d_hkl_from_reciprocal_amd(amd_rec: np.ndarray) -> np.ndarray:
    """Convert a reciprocal-lattice AMD (sorted |g|, ascending) into
    lattice-plane spacings d_hkl (sorted descending, XRD convention)."""
    return 2 * np.pi / np.asarray(amd_rec, float)


def d_hkl_spacings(cell: np.ndarray, n: int = 50) -> np.ndarray:
    """The n largest lattice-plane spacings d_hkl (sorted decreasing).

    Convenience wrapper: computes the reciprocal-lattice AMD and applies
    d_hkl = 2*pi / |g|. Systematic extinctions from lattice centring are
    a property of non-primitive settings; whatever cell is provided is
    used as given."""
    return d_hkl_from_reciprocal_amd(reciprocal_amd(cell, k=n))


# ----------------------------------------------------------------------
# Primitive lattice recovery (spglib-free, LLL-based)
# ----------------------------------------------------------------------

def _lll_reduce(basis: np.ndarray, delta: float = 0.75) -> np.ndarray:
    """Lenstra-Lenstra-Lovasz reduction of a real 3x3 basis (rows are
    basis vectors). Pure-numpy implementation. Returns a reduced basis
    spanning the same lattice, with short, near-orthogonal rows."""
    B = np.array(basis, dtype=float)
    n = B.shape[0]

    def gram_schmidt(B):
        Bs = np.zeros_like(B)
        mu = np.zeros((n, n))
        for i in range(n):
            Bs[i] = B[i]
            for j in range(i):
                mu[i, j] = np.dot(B[i], Bs[j]) / np.dot(Bs[j], Bs[j])
                Bs[i] = Bs[i] - mu[i, j] * Bs[j]
        return Bs, mu

    Bs, mu = gram_schmidt(B)
    k = 1
    while k < n:
        for j in range(k - 1, -1, -1):
            if abs(mu[k, j]) > 0.5:
                B[k] = B[k] - round(mu[k, j]) * B[j]
                Bs, mu = gram_schmidt(B)
        if np.dot(Bs[k], Bs[k]) >= (delta - mu[k, k - 1] ** 2) * np.dot(
                Bs[k - 1], Bs[k - 1]):
            k += 1
        else:
            B[[k, k - 1]] = B[[k - 1, k]]
            Bs, mu = gram_schmidt(B)
            k = max(k - 1, 1)
    return B


def _lll_reduce_rectangular(gens: np.ndarray) -> np.ndarray:
    """Reduce a set of >=3 generating vectors (rows) of a rank-3 lattice
    to a short basis. Works by repeatedly LLL-reducing 3-subsets is
    overkill; instead we use a simple integer-free approach: orthogonal
    projection deflation combined with pairwise size reduction."""
    V = np.array(gens, float)
    # remove near-duplicates / zeros
    V = V[np.linalg.norm(V, axis=1) > 1e-8]
    # Greedy shortest-vector style reduction
    changed = True
    while changed:
        changed = False
        V = V[np.argsort(np.linalg.norm(V, axis=1))]
        for i in range(len(V)):
            for j in range(len(V)):
                if i == j:
                    continue
                vj2 = np.dot(V[j], V[j])
                if vj2 < 1e-12:
                    continue
                c = round(np.dot(V[i], V[j]) / vj2)
                if c != 0:
                    newvi = V[i] - c * V[j]
                    if np.linalg.norm(newvi) < np.linalg.norm(V[i]) - 1e-10:
                        V[i] = newvi
                        changed = True
    return V[np.linalg.norm(V, axis=1) > 1e-8]


def _select_primitive(reduced: np.ndarray, target_vol: float,
                      tol: float) -> np.ndarray:
    """From a reduced generating set, pick 3 independent vectors whose
    parallelepiped volume matches ``target_vol`` (the primitive volume)."""
    order = np.argsort(np.linalg.norm(reduced, axis=1))
    R = reduced[order]
    m = len(R)
    best = None
    for a in range(m):
        for b in range(a + 1, m):
            for c in range(b + 1, m):
                M = R[[a, b, c]]
                vol = abs(np.linalg.det(M))
                if vol < tol:
                    continue
                if abs(vol - target_vol) < tol * max(1.0, target_vol):
                    # prefer the most orthogonal / shortest such triple
                    score = np.sum(np.linalg.norm(M, axis=1))
                    if best is None or score < best[0]:
                        best = (score, M.copy())
    if best is None:
        # fall back: first 3 independent vectors
        chosen = []
        for v in R:
            if len(chosen) == 0:
                chosen.append(v)
            else:
                mat = np.array(chosen + [v])
                if np.linalg.matrix_rank(mat, tol=tol) > len(chosen):
                    chosen.append(v)
            if len(chosen) == 3:
                break
        return np.array(chosen)
    return best[1]


def primitive_lattice(
    cell: np.ndarray,
    frac_coords: np.ndarray,
    species: Sequence[str],
    tol: float = 1e-4,
) -> np.ndarray:
    """Recover the primitive lattice of a (possibly super-) cell, using
    only linear algebra -- no symmetry detection / spglib.

    The primitive lattice is generated by the original cell vectors
    together with every difference vector between atoms of the *same*
    species (such a difference vector is a lattice translation iff it maps
    the structure onto itself). We collect candidate translations, keep
    those that are genuine symmetry translations of the whole structure,
    add the cell vectors, and LLL-reduce the resulting generating set to
    a primitive basis.

    This is deterministic and continuous; it uses a numerical tolerance
    ``tol`` only to test whether a mapped structure coincides with the
    original (a mild, well-conditioned comparison, unlike spglib's
    symmetry thresholds)."""
    cell = np.asarray(cell, float)
    frac = np.mod(np.asarray(frac_coords, float), 1.0)
    species = list(species)
    n = len(frac)

    # candidate translations: same-species fractional differences to atom 0
    ref_sp = species[0]
    cand = [frac[i] - frac[0] for i in range(n) if species[i] == ref_sp]

    def is_symmetry_translation(t):
        shifted = np.mod(frac + t, 1.0)
        # match each shifted atom to an original atom of same species
        for i in range(n):
            diff = np.mod(shifted[i] - frac + 0.5, 1.0) - 0.5
            dist = np.linalg.norm(diff @ cell, axis=1)
            hits = np.where(dist < tol)[0]
            if not any(species[j] == species[i] for j in hits):
                return False
        return True

    good = [t for t in cand if is_symmetry_translation(t)]

    # generating set (in cartesian): symmetry translations + cell vectors
    gens = [t @ cell for t in good if np.linalg.norm(t @ cell) > tol]
    gens.extend(list(cell))
    gens = np.array(gens)

    # Reduce to a 3-D basis: pick the lattice spanned by all generators.
    # Use the fact that the primitive cell volume = supercell volume / N,
    # where N = number of symmetry translations (incl. identity).
    n_trans = len(good)
    target_vol = abs(np.linalg.det(cell)) / n_trans

    # Build an integer combination basis via LLL on the generator set:
    # stack generators, LLL-reduce, take the 3 shortest independent rows.
    reduced = _lll_reduce_rectangular(gens)
    # select 3 linearly independent shortest vectors matching target volume
    prim = _select_primitive(reduced, target_vol, tol)
    return prim


def lattice_amd_primitive(
    cell: np.ndarray,
    frac_coords: np.ndarray,
    species: Sequence[str],
    k: int = 100,
    tol: float = 1e-4,
) -> np.ndarray:
    """Supercell-safe lattice AMD: recover the primitive lattice first
    (spglib-free, via ``primitive_lattice``), then take its AMD. Because
    the primitive lattice is identical for a crystal and any supercell of
    it, this descriptor is supercell-safe."""
    prim = primitive_lattice(cell, frac_coords, species, tol=tol)
    return lattice_amd(prim, k=k)


# ----------------------------------------------------------------------
# Lattice recovery from the AMD length spectrum (Schiemann-complete)
# ----------------------------------------------------------------------
# Recover a cell whose lattice AMD matches a target spectrum. By Schiemann's
# theorem the length spectrum determines the lattice uniquely in 3D. We
# reconstruct the Gram matrix G directly (squared lengths are values of
# Q(n) = n^T G n): the smallest is |a|^2, and each off-diagonal follows from the
# parallelogram law |u +- v|^2 = |u|^2 + |v|^2 +- 2 u.v (the pair in the spectrum
# summing to 2(|u|^2+|v|^2)). Candidates are verified against the full spectrum
# and, with diverse random seeds, polished by L-BFGS-B. Pure numpy/scipy, so it
# runs in any environment (no JAX). This is Stage 1 of a two-stage decode.


def _lat_lengths(cell: np.ndarray, k: int, shell: int) -> np.ndarray:
    r = np.arange(-shell, shell + 1)
    combos = np.array(np.meshgrid(r, r, r)).T.reshape(-1, 3)
    d = np.sort(np.linalg.norm(combos @ cell, axis=1))
    return d[d > 1e-9][:k]


def _cell_from_params(p):
    return np.array([[p[0], 0.0, 0.0], [p[1], p[2], 0.0], [p[3], p[4], p[5]]])


def _params_from_cell(C):
    return np.array([C[0, 0], C[1, 0], C[1, 1], C[2, 0], C[2, 1], C[2, 2]])


def _in_spectrum(T, w, tol):
    i = np.searchsorted(T, w)
    for j in (i - 1, i):
        if 0 <= j < len(T) and abs(T[j] - w) < tol:
            return True
    return False


def _cross_terms(T, sa, sb, tol):
    tot = 2 * (sa + sb)
    gmax = 0.5 * min(sa, sb) + tol
    gs = {0.0} if _in_spectrum(T, sa + sb, tol) else set()
    for v in T:
        if v > tot + tol:
            break
        if _in_spectrum(T, tot - v, tol):
            g = 0.5 * (v - (sa + sb))
            if abs(g) <= gmax:
                gs.add(round(g, 8))
    return sorted(gs)


def recover_lattice(
    amd_lat,
    *,
    n_shell: int = 4,
    tol_rel: float = 3e-3,
    n_random: int = 40,
    seed: int = 0,
) -> tuple[np.ndarray, float]:
    """Recover a lower-triangular cell whose lattice AMD matches ``amd_lat``.

    ``amd_lat`` is the sorted list of shortest lattice-vector lengths (the lattice
    block of ``R``, i.e. ``a0_lat * lattice_shape``). Returns ``(cell, residual)``
    with ``residual = || lattice_amd(cell) - amd_lat ||`` (~0 on success). Robust
    across Bravais classes; pure numpy/scipy (no JAX)."""
    from scipy.optimize import minimize

    la = np.asarray(amd_lat, float)
    k = len(la)
    T = np.sort(la ** 2)
    tol = tol_rel * T[0]
    s1 = T[0]
    smalls = sorted({round(t, 8) for t in T[:min(len(T), 20)]})

    seeds = []
    Gc = []
    for s2, s3 in itertools.product(smalls, smalls):
        if s2 < s1 - tol or s3 < s2 - tol:
            continue
        for g12 in _cross_terms(T, s1, s2, tol):
            for g13 in _cross_terms(T, s1, s3, tol):
                for g23 in _cross_terms(T, s2, s3, tol):
                    G = np.array([[s1, g12, g13], [g12, s2, g23], [g13, g23, s3]])
                    try:
                        C = np.linalg.cholesky(G)
                    except np.linalg.LinAlgError:
                        continue
                    Gc.append((float(np.linalg.norm(_lat_lengths(C, k, n_shell) ** 2 - T)), C))
    Gc.sort(key=lambda x: x[0])
    seeds += [_params_from_cell(C) for _, C in Gc[:12]]

    rng = np.random.default_rng(seed)
    a0 = np.sqrt(s1)
    seeds.append(np.array([a0, 0.0, a0, 0.0, 0.0, a0]))
    for _ in range(n_random):
        scale = a0 * rng.uniform(0.03, 1.0)
        d = a0 * (0.9 + np.abs(rng.normal(0, 0.5, 3)))
        o = rng.normal(0, scale, 3)
        seeds.append(np.array([d[0], o[0], d[1], o[1], o[2], d[2]]))

    def loss(p):
        return float(np.sum((_lat_lengths(_cell_from_params(p), k, n_shell) - la) ** 2))

    best = None
    for p0 in seeds:
        res = minimize(loss, p0, method="L-BFGS-B",
                       options=dict(maxiter=2000, ftol=1e-15, gtol=1e-12))
        err = float(max(res.fun, 0.0)) ** 0.5
        if best is None or err < best[1]:
            best = (_cell_from_params(res.x), err)
    return best


def recover_lattice_from_rep(R, k: int, **kwargs) -> tuple[np.ndarray, float]:
    """Recover the cell from a full representation vector.
    ``R = [a0, crystal_shape(k), a0_lat, lattice_shape(k_lat)]``; the lattice AMD is
    ``a0_lat * lattice_shape``."""
    R = np.asarray(R, float)
    return recover_lattice(R[k + 1] * R[k + 2:], **kwargs)

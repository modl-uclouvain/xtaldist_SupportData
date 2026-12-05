"""
Gradient-based inversion of the differentiable representation, with a
basin-hopping driver.

Given a target representation ``R(T)`` and a differentiable ``rep_fn(frac, cell)``
(from ``make_rep``), we search for a structure ``S`` with ``R(S) = R(T)`` by
minimising ``f(x) = || R(S(x)) - R(T) ||^2`` over a rigid-motion-free
parameterisation:

    cell  : lower-triangular  L = [[l1,0,0],[l2,l3,0],[l4,l5,l6]]   (6 dof)
    motif : atom 0 pinned at the origin; remaining atoms free       (3(n-1) dof)

Exact JAX gradients let us use L-BFGS instead of Nelder--Mead (far fewer
function evaluations). Because the landscape is non-convex and only piecewise
smooth, a single local descent is not enough away from the target; the cheap
gradients make a **basin-hopping** outer loop affordable, which is what
``basin_hopping_invert`` / ``reconstruct`` provide.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import minimize, basinhopping

__all__ = [
    "params_to_frac_cell",
    "frac_cell_to_params",
    "make_loss",
    "local_invert",
    "basin_hopping_invert",
    "reconstruct",
    "polish_motif",
    "decode_occupancy",
]


def params_to_frac_cell(x, n: int):
    """Map a parameter vector ``x`` (6 lower-triangular cell params + 3(n-1)
    free fractional coords) to ``(frac, cell)`` with atom 0 at the origin."""
    l1, l2, l3, l4, l5, l6 = x[:6]
    cell = jnp.stack([
        jnp.stack([l1, jnp.zeros_like(l1), jnp.zeros_like(l1)]),
        jnp.stack([l2, l3, jnp.zeros_like(l1)]),
        jnp.stack([l4, l5, l6]),
    ])
    frac = jnp.concatenate([jnp.zeros((1, 3)), x[6:].reshape(n - 1, 3)], axis=0)
    return frac, cell


def frac_cell_to_params(frac, cell) -> np.ndarray:
    """Inverse of ``params_to_frac_cell``: rotate the cell to lower-triangular
    (via QR, positive diagonal) and translate atom 0 to the origin. Use to build
    a warm start ``x0`` from an existing structure."""
    C = np.asarray(cell, dtype=float)
    Q, R = np.linalg.qr(C.T)
    L = R.T * np.sign(np.diag(R))            # lower-triangular, positive diagonal
    frac = np.asarray(frac, dtype=float)
    frac = np.mod(frac - frac[0], 1.0)
    cell_params = np.array([L[0, 0], L[1, 0], L[1, 1], L[2, 0], L[2, 1], L[2, 2]])
    return np.concatenate([cell_params, frac[1:].ravel()])


def make_loss(
    rep_fn: Callable,
    target_rep,
    n: int,
    *,
    min_len: float = 0.5,
    barrier: float = 1e3,
) -> Callable[[np.ndarray], tuple[float, np.ndarray]]:
    """Build ``f_and_grad(x) -> (value, gradient)`` (numpy) for scipy optimisers.

    ``f = ||rep_fn(S(x)) - target||^2`` plus a soft barrier keeping the cell's
    diagonal lengths above ``min_len`` (so basin-hopping steps cannot wander into
    degenerate cells). The barrier is subdifferentiable, so gradients stay usable."""
    tr = jnp.asarray(target_rep)

    def loss(x):
        frac, cell = params_to_frac_cell(x, n)
        d = rep_fn(frac, cell) - tr
        diag = jnp.stack([x[0], x[2], x[5]])
        pen = jnp.sum(jax.nn.relu(min_len - diag) ** 2)
        return jnp.sum(d ** 2) + barrier * pen

    vg = jax.jit(jax.value_and_grad(loss))

    def f_and_grad(x):
        v, g = vg(jnp.asarray(x, dtype=float))
        return float(v), np.asarray(g, dtype=float)

    return f_and_grad


def local_invert(f_and_grad, x0, *, maxiter: int = 2000):
    """One L-BFGS-B descent from ``x0`` using the exact JAX gradient."""
    return minimize(
        f_and_grad, np.asarray(x0, dtype=float), jac=True, method="L-BFGS-B",
        options=dict(maxiter=maxiter, ftol=1e-16, gtol=1e-14),
    )


def basin_hopping_invert(
    f_and_grad, x0, *, n_iter: int = 30, stepsize: float = 0.4,
    seed: int = 0, T: float = 1.0, maxiter: int = 2000,
):
    """Basin-hopping over L-BFGS-B local descents (each using the JAX gradient)."""
    minimizer_kwargs = dict(
        method="L-BFGS-B", jac=True,
        options=dict(maxiter=maxiter, ftol=1e-16, gtol=1e-14),
    )
    return basinhopping(
        f_and_grad, np.asarray(x0, dtype=float), niter=n_iter,
        minimizer_kwargs=minimizer_kwargs, seed=seed, stepsize=stepsize, T=T,
    )


def reconstruct(
    rep_fn: Callable,
    target_rep,
    n: int,
    *,
    x0: Optional[np.ndarray] = None,
    n_iter: int = 30,
    stepsize: float = 0.4,
    seed: int = 0,
    cell_scale: float = 4.0,
):
    """Invert ``rep_fn`` to a structure matching ``target_rep`` by basin-hopping.

    If ``x0`` is None a random rigid-motion-free start is drawn (positive cell
    diagonals). Returns the scipy ``OptimizeResult``; ``result.x`` maps back to a
    structure via ``params_to_frac_cell`` (or ``bridge.structure_from_arrays``).
    ``result.fun`` is the squared representation distance; its square root is the
    representation distance ``|| R(S) - R(T) ||``."""
    rng = np.random.default_rng(seed)
    if x0 is None:
        diag = np.abs(rng.normal(cell_scale, 1.0, 3)) + 1.0
        off = rng.normal(0.0, 1.0, 3)
        cell_params = np.array([diag[0], off[0], diag[1], off[1], off[2], diag[2]])
        motif = rng.uniform(0.0, 1.0, 3 * (n - 1))
        x0 = np.concatenate([cell_params, motif])
    f_and_grad = make_loss(rep_fn, target_rep, n)
    return basin_hopping_invert(
        f_and_grad, x0, n_iter=n_iter, stepsize=stepsize, seed=seed,
    )


def polish_motif(cell, frac0, site_emb, target_R, *, k=40, w_chem=0.0,
                 k_lat=None, n_shell=3, maxiter=5000):
    """Tighten a decoded motif against the target representation.

    Given a fixed ``cell`` and an initial motif ``frac0`` (e.g. a MACE-relaxed
    structure, whose R matches the target only loosely), minimise
    ``|| rep(frac, cell) - target_R ||`` over the fractional coordinates with the
    exact JAX gradient (L-BFGS-B), warm-started from ``frac0``. Returns
    ``(frac, residual)``. This is the optional final polish that sharpens the
    representation fit after energy-relaxed structure solution."""
    from scipy.optimize import minimize
    from .descriptor import rep as _rep, make_shifts

    frac0 = np.asarray(frac0, float)
    n = len(frac0)
    if k_lat is None:
        k_lat = k
    shifts = make_shifts(n_shell)
    cell_j = jnp.asarray(np.asarray(cell, float))
    se = jnp.asarray(np.asarray(site_emb, float))
    tR = jnp.asarray(np.asarray(target_R, float))

    def loss(x):
        return jnp.sum((_rep(x.reshape(n, 3), cell_j, k, shifts, w_chem, se, k_lat) - tR) ** 2)

    vg = jax.jit(jax.value_and_grad(loss))

    def fg(x):
        v, g = vg(jnp.asarray(x))
        return float(v), np.asarray(g, dtype=float)

    res = minimize(fg, frac0.ravel(), jac=True, method="L-BFGS-B",
                   options=dict(maxiter=maxiter, ftol=1e-16, gtol=1e-14))
    return res.x.reshape(n, 3), float(max(res.fun, 0.0)) ** 0.5


def decode_occupancy(cell, frac, target, elements, *, k=None, w_assign=None,
                     embedding=None, comp_amounts=None, allow_vacancy=False,
                     comp_weight=1.0, n_shell=3, n_starts=8, seed=0, maxiter=800):
    """Recover per-site fractional occupancies from the representation (partial
    occupancy / solid-solution decode).

    Where ``decode_species`` solves a *discrete* assignment, this solves its
    *continuous* relaxation: with the cell and positions fixed, each site carries a
    distribution over the candidate ``elements`` (plus an optional vacancy), and the
    occupancy-weighted site embedding makes the chemically weighted block
    ``AMD_{w_assign}/a0`` a differentiable function of the occupancies. We minimise
    ``|| block(occ) - target.crystal_shape_assign ||`` with the exact JAX gradient
    (multi-start L-BFGS), optionally constraining the per-element totals to
    ``comp_amounts`` (e.g. from ``recover_composition_amounts``) so the overall
    composition -- which the block sees only weakly (it encodes per-site *contrast*)
    -- is pinned by the histogram level. Returns ``(occ, residual)`` with ``occ`` the
    ``(n, len(elements))`` occupancy matrix (columns ordered as ``elements``)."""
    from scipy.optimize import minimize
    from .descriptor import amd as _amd, make_shifts
    from ..embeddings import Embedding, load_embeddings

    if target.crystal_shape_assign is None:
        raise ValueError("target has no crystal_shape_assign block (build R with w_assign=...)")
    w_assign = target.w_assign if w_assign is None else w_assign
    a0 = target.a0
    tgt = jnp.asarray(np.asarray(target.crystal_shape_assign, float))
    k = len(target.crystal_shape_assign) if k is None else k
    emb = load_embeddings(embedding or Embedding.SUBSTITUTION)
    E = jnp.asarray(np.array([emb[e] for e in elements], float))    # (m, d)
    m, n = len(elements), len(frac)
    ncol = m + (1 if allow_vacancy else 0)
    shifts = make_shifts(n_shell)
    fj = jnp.asarray(np.mod(np.asarray(frac, float), 1.0))
    cj = jnp.asarray(np.asarray(cell, float))
    ca = None if comp_amounts is None else jnp.asarray(np.asarray(comp_amounts, float))

    def occ_of(theta):
        p = jax.nn.softmax(theta.reshape(n, ncol), axis=1)          # rows sum to 1
        return p[:, :m]                                             # drop vacancy slot

    def loss(theta):
        occ = occ_of(theta)
        a = _amd(fj, cj, k, shifts, w_chem=w_assign, site_emb=occ @ E) / a0
        L = jnp.sum((a - tgt) ** 2)
        if ca is not None:
            L = L + comp_weight * jnp.sum((occ.sum(axis=0) - ca) ** 2)
        return L

    vg = jax.jit(jax.value_and_grad(loss))
    def fg(t):
        v, g = vg(jnp.asarray(t)); return float(v), np.asarray(g, float)

    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_starts):
        t0 = rng.normal(0.0, 1.0, n * ncol)
        r = minimize(fg, t0, jac=True, method="L-BFGS-B", options=dict(maxiter=maxiter))
        if best is None or r.fun < best.fun:
            best = r
        if best.fun < 1e-12:
            break
    occ = np.asarray(jax.nn.softmax(best.x.reshape(n, ncol), axis=1))[:, :m]
    return occ, float(max(best.fun, 0.0)) ** 0.5

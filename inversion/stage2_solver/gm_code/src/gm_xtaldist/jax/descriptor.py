"""
Differentiable AMD and extended representation, in JAX.

Pure JAX (no pymatgen): everything operates on

    frac      : (n, 3)   fractional coordinates
    cell      : (3, 3)   cell matrix (rows are lattice vectors)
    site_emb  : (n, d)   optional per-site element embedding (for chemistry)

and is differentiable with respect to ``frac`` **and** ``cell``. Use
``xtaldist.jax.enable_x64()`` before building descriptors if you need accurate
gradients (float64); JAX defaults to float32.

Two implementation details make the gradient clean (see the paper's differentiability
discussion):

* a **fixed periodic-image grid** (``make_shifts``) so the autodiff graph is
  static -- rather than a dynamically grown neighbour radius;
* the **self-image is masked before the square root**. The self term is
  ``sqrt(0)``, whose vector-Jacobian product is infinite; even though it is
  dropped from the top-k, JAX would otherwise propagate ``0 * inf = NaN``. We set
  the self *squared* distance to a large constant before the ``sqrt``.

The chemical weight follows the library's interpolated convention,
``d_w = sqrt((1-w) |dr|^2 + w |de|^2)`` with ``w = w_chem in [0, 1]``; the
additive weight of the paper maps as ``w = lam / (1 + lam)``.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import jax
import jax.numpy as jnp

__all__ = ["make_shifts", "amd", "lattice_amd", "chem_env", "rep", "make_rep"]

_LARGE = 1e12  # squared-distance sentinel used to drop the self image
# Fixed image-grid half-width for the chem_env lattice sum.  Must match
# ``xtaldist.representation.CHEM_ENV_NSHELL`` so the differentiable descriptor
# and the numpy target agree to float precision (exact inversion round-trips).
_CHEM_ENV_NSHELL = 3


def make_shifts(n_shell: int = 3) -> jnp.ndarray:
    """Integer lattice-image offsets in ``[-n_shell, n_shell]^3`` as an
    ``(M, 3)`` array. A fixed grid keeps the autodiff graph static; choose
    ``n_shell`` large enough that the k-th neighbour is inside the box."""
    r = np.arange(-n_shell, n_shell + 1)
    a, b, c = np.meshgrid(r, r, r, indexing="ij")
    combos = np.stack([a.ravel(), b.ravel(), c.ravel()], axis=1)
    return jnp.asarray(combos, dtype=float)


def amd(
    frac: jnp.ndarray,
    cell: jnp.ndarray,
    k: int,
    shifts: jnp.ndarray,
    w_chem: float = 0.0,
    site_emb: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    """Augmented AMD vector of length ``k`` (differentiable in ``frac`` and ``cell``).

    For each atom the distances to all periodic images on ``shifts`` are formed,
    the self image is dropped, the list is sorted and truncated to the ``k``
    nearest, and the sorted lists are averaged over atoms. With ``site_emb`` and
    ``w_chem > 0`` the augmented distance is used (the chemical term is constant
    in the geometry, so it does not disturb the coordinate/cell gradient)."""
    n = frac.shape[0]
    cart = frac @ cell                                        # (n, 3)
    img = (frac[:, None, :] + shifts[None, :, :]) @ cell      # (n, M, 3)
    diff = cart[:, None, None, :] - img[None, :, :, :]        # (i, j, m, 3)
    sq = jnp.sum(diff ** 2, axis=-1)                          # (i, j, m)

    if site_emb is not None and w_chem > 0.0:
        e = jnp.asarray(site_emb)
        de2 = jnp.sum((e[:, None, :] - e[None, :, :]) ** 2, axis=-1)  # (i, j)
        sq = (1.0 - w_chem) * sq + w_chem * de2[:, :, None]

    # mask the self image (i == j and shift == 0) before the sqrt
    shift0 = jnp.all(shifts == 0, axis=1)                     # (M,)
    self_mask = jnp.eye(n)[:, :, None] * shift0[None, None, :]
    sq = jnp.where(self_mask > 0, _LARGE, sq)

    d = jnp.sqrt(sq.reshape(n, -1))
    return jnp.sort(d, axis=1)[:, :k].mean(axis=0)


def lattice_amd(cell: jnp.ndarray, k: int, shifts: jnp.ndarray) -> jnp.ndarray:
    """Bare-lattice AMD: sorted lengths of the ``k`` shortest nonzero lattice
    vectors ``n @ cell`` (pins the metric tensor). Differentiable in ``cell``."""
    vecs = shifts @ cell
    sq = jnp.sum(vecs ** 2, axis=1)
    sq = jnp.where(jnp.all(shifts == 0, axis=1), _LARGE, sq)
    return jnp.sort(jnp.sqrt(sq))[:k]


def chem_env(
    frac: jnp.ndarray,
    cell: jnp.ndarray,
    comp_emb: jnp.ndarray,
    a0: jnp.ndarray,
    sigmas: jnp.ndarray,
    shifts: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    """Differentiable absolute-chemistry moments (twin of
    ``representation.chem_environment_moments``), one scalar per length scale::

        v_t = (1/n) sum_i sum_{j,image} exp(-|r_ij|^2 / (a0*sigma_t)^2) * (p_j - mean_p)

    Uses its own fixed ``[-_CHEM_ENV_NSHELL, _CHEM_ENV_NSHELL]^3`` image grid --
    the same grid and the same Gaussian-on-squared-distance kernel as the numpy
    builder, so the two agree to float precision (exact inversion round-trips).
    The self image (i == j, shift 0) is masked to ``_LARGE`` before weighting, so
    its Gaussian weight underflows to 0 with no ``inf`` gradient (and no ``sqrt``
    is taken at all). Uses the *absolute* neighbour coordinate ``p_j``, so it
    separates a structure from its global-swap antistructure -- which the
    augmented AMD cannot."""
    if shifts is None:
        shifts = make_shifts(_CHEM_ENV_NSHELL)
    n = frac.shape[0]
    p = jnp.asarray(comp_emb).ravel()
    dp = p - jnp.mean(p)                                      # (n,)
    cart = frac @ cell                                       # (n, 3)
    img = (frac[:, None, :] + shifts[None, :, :]) @ cell      # (j, M, 3)
    diff = cart[:, None, None, :] - img[None, :, :, :]        # (i, j, M, 3)
    sq = jnp.sum(diff ** 2, axis=-1)                          # (i, j, M)

    shift0 = jnp.all(shifts == 0, axis=1)                     # (M,)
    self_mask = jnp.eye(n)[:, :, None] * shift0[None, None, :]
    sq = jnp.where(self_mask > 0, _LARGE, sq)

    sig = jnp.asarray(sigmas).ravel()                        # (T,)
    # Gaussian (width a0*sig_t) straight from squared distance; no sqrt.
    w = jnp.exp(-sq[None] / (a0 * sig[:, None, None, None]) ** 2)  # (T, i, j, M)
    return jnp.sum(w * dp[None, None, :, None], axis=(1, 2, 3)) / n


def rep(
    frac: jnp.ndarray,
    cell: jnp.ndarray,
    k: int = 40,
    shifts: Optional[jnp.ndarray] = None,
    w_chem: float = 0.0,
    site_emb: Optional[jnp.ndarray] = None,
    k_lat: Optional[int] = None,
    w_assign: Optional[float] = None,
    comp_emb: Optional[jnp.ndarray] = None,
    n_moments: int = 0,
    chem_env_sigmas: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    """The representation R = (a0, AMD_w(k)/a0, a0_lat, AMD_lat(k)/a0_lat).

    A scale/shape split of both the crystal and the lattice (mirrors
    ``xtaldist.representation.CrystalRep.vector``), fully differentiable in
    ``frac`` and ``cell``. ``w_chem`` is a single interpolated weight in [0, 1].
    The lattice blocks are taken from ``cell`` as given -- for the inversion
    decoder this is the primitive cell being searched, so no primitive-lattice
    recovery is needed in the differentiable path.

    Optional composition blocks (mirroring ``structure_to_rep``): with
    ``w_assign`` a second, chemically weighted crystal shape ``AMD_{w_assign}/a0``
    is appended (carries the species -> site assignment); with ``comp_emb`` (a
    per-site 1-D composition key) and ``n_moments`` the raw moments
    ``mean_i(comp_emb^j)`` are appended (pin the composition multiset; constant in
    the geometry, so they do not disturb the coordinate/cell gradient)."""
    if shifts is None:
        shifts = make_shifts(3)
    if k_lat is None:
        k_lat = k
    # crystal scale (geometric AMD(1)) and dimensionless shape
    a0 = amd(frac, cell, 1, shifts, w_chem=0.0, site_emb=None)[0]
    crystal_shape = amd(frac, cell, k, shifts, w_chem=w_chem, site_emb=site_emb) / a0
    # lattice scale (shortest lattice vector) and dimensionless shape
    la = lattice_amd(cell, k_lat, shifts)
    a0_lat = la[0]
    lattice_shape = la / a0_lat
    blocks = [a0[None], crystal_shape, a0_lat[None], lattice_shape]
    if w_assign is not None:
        blocks.append(amd(frac, cell, k, shifts, w_chem=w_assign, site_emb=site_emb) / a0)
    if comp_emb is not None and n_moments > 0:
        p = jnp.asarray(comp_emb).ravel()
        blocks.append(jnp.stack([jnp.mean(p ** j) for j in range(1, n_moments + 1)]))
    if comp_emb is not None and chem_env_sigmas is not None:
        # dedicated grid (shifts=None -> make_shifts(_CHEM_ENV_NSHELL)) so the
        # block never couples to the AMD's n_shell and always matches the numpy
        # target's fixed grid.
        blocks.append(chem_env(frac, cell, comp_emb, a0,
                               jnp.asarray(chem_env_sigmas), None))
    return jnp.concatenate(blocks)


def make_rep(
    k: int = 40,
    n_shell: int = 3,
    w_chem: float = 0.0,
    site_emb: Optional[np.ndarray] = None,
    k_lat: Optional[int] = None,
    w_assign: Optional[float] = None,
    comp_emb: Optional[np.ndarray] = None,
    n_moments: int = 0,
    chem_env_sigmas: Optional[np.ndarray] = None,
):
    """Build a jitted ``rep_fn(frac, cell) -> R`` with a fixed configuration.

    ``site_emb`` (and the image grid, k, weight) are baked in; the returned
    closure is differentiable and jit-compiled, ready for the inversion driver.
    The optional composition blocks (``w_assign`` / ``comp_emb`` + ``n_moments``)
    and the absolute-chemistry block (``comp_emb`` + ``chem_env_sigmas``) are baked
    in the same way (see ``rep``)."""
    shifts = make_shifts(n_shell)
    emb = None if site_emb is None else jnp.asarray(site_emb)
    cemb = None if comp_emb is None else jnp.asarray(comp_emb)
    csig = None if chem_env_sigmas is None else jnp.asarray(chem_env_sigmas)

    def _rep(frac, cell):
        return rep(frac, cell, k=k, shifts=shifts, w_chem=w_chem,
                   site_emb=emb, k_lat=k_lat, w_assign=w_assign,
                   comp_emb=cemb, n_moments=n_moments, chem_env_sigmas=csig)

    return jax.jit(_rep)

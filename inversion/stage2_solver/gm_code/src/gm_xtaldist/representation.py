"""
The representation R of a periodic crystal.

R is a compact, isometry-invariant, supercell-safe descriptor built from the
Average Minimum Distance, organised as a *scale/shape split* of both the crystal
and its lattice:

    R = ( a0,  AMD_lambda(k)/a0,  a0_lat,  AMD_lat(k)/a0_lat )

      a0            crystal length scale = AMD(1) (average nearest-neighbour
                    distance, purely geometric)
      AMD_lambda/a0 dimensionless crystal shape (atomic environments + chemistry
                    at chemical weight lambda = w_chem)
      a0_lat        lattice length scale = AMD_lat(1) (shortest primitive-lattice
                    vector)
      AMD_lat/a0_lat dimensionless lattice shape (axis ratios and angles)

Both lattice quantities are computed on the *primitive* lattice, recovered by
linear algebra (no symmetry library), so the whole representation is
supercell-safe.

There is no stored "invertible core": the structure is not carried inside R.
Recovering a structure from R is the *completeness* question -- generically R
determines the crystal (up to isometry-with-reflection), and the structure is
obtained by *inverting* R (see ``xtaldist.jax`` for the gradient-based decoder).
The element species (composition) are carried alongside R as side information;
``d_hkl`` (the reciprocal dual of the lattice AMD) is retained as interpretive
metadata only and is not part of the R vector.

Chemical weighting follows the library convention: ``w_chem`` in [0, 1]
interpolates between a purely geometric crystal shape (w_chem=0) and a purely
chemical one (w_chem=1). ``a0`` is always purely geometric so that it remains a
physical length.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Any, Optional

import numpy as np
from pymatgen.core import Structure

from .amd import compute_amd
from .augmented import build_augmented
from .embeddings import Embedding, load_embeddings
from .io import structure_site_embeddings
from .lattice import (
    lattice_amd,
    primitive_lattice,
    reciprocal_amd,
    d_hkl_from_reciprocal_amd,
)

__all__ = [
    "CrystalRep",
    "structure_to_rep",
    "representation_vector",
    "site_species",
    "recover_n",
    "recover_composition",
    "recover_composition_amounts",
    "decode_species",
]


@dataclass
class CrystalRep:
    """The representation R of a periodic crystal (scale/shape split).

    Fields entering the R vector (AMD_lat is the AMD of the recovered
    *primitive* lattice, not of the input cell):
        a0            : float       -- crystal scale = AMD(1)
        crystal_shape : (k,) array  -- AMD_lambda(k) / a0
        a0_lat        : float       -- primitive-lattice scale = AMD_lat(1)
        lattice_shape : (k,) array  -- AMD_lat(k) / a0_lat  (primitive lattice)

    Optional composition blocks (present only when requested; see
    ``structure_to_rep`` with ``w_assign`` / ``n_moments``). These make the
    *composition* recoverable from R by inversion, so that decoding is complete
    (lattice -> positions -> species) rather than taking the species as side
    information:
        crystal_shape_assign : (k,) array -- AMD_{w_assign}(k)/a0, a second,
                               chemically weighted crystal shape whose neighbour
                               ordering depends on *which* species sits *where*.
                               It carries the species -> site assignment.
        emb_moments : (M,) array -- raw moments mu_j = mean_i(p_i^j), j=1..M, of
                               the 1-D composition embedding p (e.g. Pettifor) over
                               the sites. mu_1 is the mean-embedding (the Vegard /
                               solid-solution coordinate); the first M moments pin
                               the composition *multiset* (Newton's identities).
                               Fixed length, supercell-safe (intensive), and
                               interpolable -- unlike a variable-length species tag.
                               *Caveat:* the moment inversion is ill-conditioned for
                               compositions with high multiplicity + near-degenerate
                               elements (e.g. Ni Ir6 Os); use ``comp_hist`` there.
        comp_hist : (Zmax,) array -- occupancy fraction per atomic number
                               (# sites of element Z) / n_sites. Fixed length,
                               supercell-safe (intensive), interpolable (it *is* the
                               composition simplex), and -- unlike the moments --
                               *exactly and robustly* invertible to the multiset by
                               ``round(comp_hist * n)``, for any composition.

    Side information / metadata (not part of the R vector):
        species : list[str]    -- element symbols (composition)
        w_chem  : float        -- chemical weight used for the crystal shape
        d_hkl   : (m,) array   -- lattice-plane spacings (reciprocal dual of the
                                  lattice AMD); interpretive metadata only
    """
    a0: float
    crystal_shape: np.ndarray
    a0_lat: float
    lattice_shape: np.ndarray
    species: list

    w_chem: float = 0.0
    d_hkl: Optional[np.ndarray] = field(default=None)

    # optional composition blocks (see structure_to_rep w_assign / n_moments)
    crystal_shape_assign: Optional[np.ndarray] = None
    emb_moments: Optional[np.ndarray] = None
    comp_hist: Optional[np.ndarray] = None
    w_assign: Optional[float] = None
    comp_embedding: Optional[str] = None

    # optional absolute-chemistry block (see structure_to_rep chem_env_sigmas):
    # breaks the antistructure (global A<->B swap) blindness of the AMD, which
    # sees chemistry only through the symmetric |e_i - e_j|.
    chem_env: Optional[np.ndarray] = None
    chem_env_sigmas: Optional[Any] = None   # length scales used to build chem_env

    # -- the R vector --------------------------------------------------

    def vector(self) -> np.ndarray:
        """The flat representation vector.

        R = [a0, crystal_shape, a0_lat, lattice_shape] of length ``2k + 2``,
        followed -- only when the optional composition blocks are present -- by
        ``crystal_shape_assign`` (length k) and/or ``emb_moments`` (length M).
        The base layout is unchanged when no composition blocks are requested."""
        parts = [
            np.array([self.a0], float),
            np.asarray(self.crystal_shape, float),
            np.array([self.a0_lat], float),
            np.asarray(self.lattice_shape, float),
        ]
        if self.crystal_shape_assign is not None:
            parts.append(np.asarray(self.crystal_shape_assign, float))
        if self.emb_moments is not None:
            parts.append(np.asarray(self.emb_moments, float))
        if self.comp_hist is not None:
            parts.append(np.asarray(self.comp_hist, float))
        if self.chem_env is not None:
            parts.append(np.asarray(self.chem_env, float))
        return np.concatenate(parts)

    # -- serialisation -------------------------------------------------

    def to_dict(self) -> dict:
        d = asdict(self)
        for key, val in d.items():
            if isinstance(val, np.ndarray):
                d[key] = val.tolist()
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "CrystalRep":
        kw = dict(d)
        for key in ("crystal_shape", "lattice_shape", "d_hkl",
                    "crystal_shape_assign", "emb_moments", "comp_hist",
                    "chem_env"):
            if kw.get(key) is not None:
                kw[key] = np.asarray(kw[key], float)
        return cls(**kw)

    def to_json(self, **kwargs) -> str:
        return json.dumps(self.to_dict(), **kwargs)

    @classmethod
    def from_json(cls, s: str) -> "CrystalRep":
        return cls.from_dict(json.loads(s))


def site_species(structure: Structure) -> list:
    """Per-site species key, occupancy-aware: the element symbol for an ordered
    site, or a canonical sorted tuple of ``(symbol, occupancy)`` for a partially
    occupied (disordered) site. The keys are comparable/hashable, so they serve both
    as composition side information and as the coincidence test in the
    primitive-lattice recovery (two sites match iff their occupancy patterns agree)."""
    keys = []
    for site in structure:
        if site.is_ordered:
            keys.append(site.specie.symbol)
        else:
            keys.append(tuple(sorted((sp.symbol, round(float(occ), 6))
                                     for sp, occ in site.species.items())))
    return keys


# Squared-distance sentinel for the masked self-image (mirrors the JAX path).
_CHEM_ENV_LARGE = 1e12
# Fixed image-grid half-width for the chem_env lattice sum.  Shared by the numpy
# builder and the JAX descriptor so the two agree to float precision (exact
# inversion round-trips).  The Gaussian kernel below decays well inside this box.
CHEM_ENV_NSHELL = 3


def _integer_shifts(n_shell: int) -> np.ndarray:
    """Integer lattice-image offsets in ``[-n_shell, n_shell]^3`` as ``(M, 3)``
    floats -- the numpy twin of ``xtaldist.jax.descriptor.make_shifts``."""
    r = np.arange(-n_shell, n_shell + 1)
    a, b, c = np.meshgrid(r, r, r, indexing="ij")
    return np.stack([a.ravel(), b.ravel(), c.ravel()], axis=1).astype(float)


def chem_environment_moments(
    structure: Structure,
    p: np.ndarray,
    a0: float,
    sigmas=(0.5, 1.0),
    n_shell: int = CHEM_ENV_NSHELL,
) -> np.ndarray:
    """Absolute-chemistry environment moments (the ``chem_env`` block of R).

    For each site ``i``, accumulate a Gaussian-geometry-weighted sum of every
    periodic image ``j`` of its *mean-centred* 1-D chemical coordinate ``p_j``::

        v_t = (1/m) sum_i sum_{j, image}
                    exp(-|r_ij|^2 / (a0 * sigma_t)^2) * (p_j - mean_p)

    one scalar per length scale ``sigma_t`` (widths in units of the
    nearest-neighbour length ``a0``, so the block is scale-aware).

    Implementation note (exact round-trips)
    ---------------------------------------
    The lattice sum runs over the *same* fixed integer image grid
    ``[-n_shell, n_shell]^3`` as ``xtaldist.jax.descriptor.chem_env``, with the
    self image (i == j, shift 0) masked before weighting, and the identical
    Gaussian kernel on squared distance.  So this numpy target and the
    differentiable JAX descriptor return the same value to float precision --
    the inversion residual can reach ~0.  The Gaussian decays inside the grid,
    so the truncated sum equals the (supercell-invariant) infinite-lattice sum.

    Why it exists
    -------------
    The crystal-shape AMD sees chemistry only through the *symmetric* pairwise
    term ``|e_i - e_j|``, so it is exactly blind to a global species swap
    A<->B (the 'antistructure'): every augmented distance is preserved and R
    collides even though the structures are non-isometric (see the injectivity
    experiment). This block depends on the *absolute* neighbour coordinate
    ``p_j`` (not a pairwise difference), so the swap changes it.

    Invariances (shared with the rest of R)
    ---------------------------------------
    * isometry-invariant: uses only interatomic distances;
    * permutation-invariant: summed over all sites;
    * supercell-safe: intensive and (via the converged Gaussian sum) equal to
      the infinite-lattice value, so a supercell reproduces it;
    * continuous: smooth Gaussian kernel, no hard neighbour cut;
    * zero for a chemically uniform crystal (mean-centring makes ``dp = 0``).
    """
    m = len(structure)
    sig = np.asarray(sigmas, float)
    dp = np.asarray(p, float) - float(np.mean(p))
    cell = np.array(structure.lattice.matrix)
    frac = np.array(structure.frac_coords)
    shifts = _integer_shifts(n_shell)                        # (M, 3)

    cart = frac @ cell                                       # (m, 3)
    img = (frac[:, None, :] + shifts[None, :, :]) @ cell      # (j, M, 3)
    diff = cart[:, None, None, :] - img[None, :, :, :]        # (i, j, M, 3)
    sq = np.sum(diff ** 2, axis=-1)                           # (i, j, M)

    shift0 = np.all(shifts == 0, axis=1)                      # (M,)
    self_mask = np.eye(m)[:, :, None] * shift0[None, None, :]
    sq = np.where(self_mask > 0, _CHEM_ENV_LARGE, sq)

    # Gaussian weights (width a0*sigma_t) straight from the squared distance.
    w = np.exp(-sq[None] / (a0 * sig[:, None, None, None]) ** 2)  # (T, i, j, M)
    return np.sum(w * dp[None, None, :, None], axis=(1, 2, 3)) / m


def structure_to_rep(
    structure: Structure,
    k: int = 100,
    *,
    w_chem: float = 0.0,
    embedding: Embedding = Embedding.PETTIFOR,
    k_lat: Optional[int] = None,
    with_metadata: bool = True,
    tol: float = 1e-4,
    w_assign: Optional[float] = None,
    n_moments: int = 0,
    comp_embedding: Embedding = Embedding.PETTIFOR,
    z_histogram: bool = False,
    max_z: int = 98,
    chem_env_sigmas: Optional[Any] = None,
    **embedding_kwargs: Any,
) -> CrystalRep:
    """Convert a pymatgen Structure to the representation R.

    Parameters
    ----------
    structure      : pymatgen Structure
    k              : number of neighbours for the AMD shapes
    w_chem         : chemical weight in [0, 1] for the crystal shape
                     (0 = purely geometric, the default; 1 = purely chemical)
    embedding      : elemental embedding used when w_chem > 0
    k_lat          : number of neighbours for the lattice AMD block (defaults to
                     ``k``). A larger ``k_lat`` carries more of the lattice length
                     spectrum, which helps lattice recovery (``recover_lattice``).
    with_metadata  : also compute the interpretive ``d_hkl`` metadata
    tol            : coincidence tolerance for the primitive-lattice recovery
    w_assign       : if given, add a second, chemically weighted crystal shape
                     AMD_{w_assign}(k)/a0 (``crystal_shape_assign``). Its neighbour
                     ordering depends on which species sits where, so it carries the
                     species -> site assignment for the composition decode.
    n_moments      : if > 0, add the first ``n_moments`` raw moments
                     mu_j = mean_i(p_i^j) of the 1-D ``comp_embedding`` over the
                     sites (``emb_moments``). mu_1 is the mean-embedding (the Vegard
                     coordinate); the first ``n_moments`` moments pin the composition
                     multiset when ``n_moments >= n``.
    comp_embedding : 1-D embedding used for ``emb_moments`` (default Pettifor).
    z_histogram    : if True, add a ``comp_hist`` block -- the occupancy fraction
                     per atomic number over ``Z in [1, max_z]``. Unlike the moments,
                     this inverts to the multiset exactly and robustly for *any*
                     composition (``recover_composition`` prefers it when present).
    max_z          : length of the ``comp_hist`` block (highest atomic number).
    chem_env_sigmas: if given (e.g. ``(0.5, 1.0)``), append the absolute-chemistry
                     ``chem_env`` block -- one geometry-weighted neighbour moment
                     of the 1-D ``comp_embedding`` per length scale (in units of
                     ``a0``). Breaks the antistructure (global A<->B swap)
                     blindness of the AMD (see ``chem_environment_moments``).
    **embedding_kwargs : forwarded to the embedding loader

    Notes
    -----
    The lattice blocks are built on the *primitive* lattice (recovered from the
    given cell by linear algebra), so the representation is supercell-safe. The
    optional composition blocks (``w_assign`` / ``n_moments``) make the species
    recoverable from R (see ``decode_species``); when both are omitted the R
    vector is exactly the base ``2k + 2`` layout.
    """
    if k_lat is None:
        k_lat = k
    cell = np.array(structure.lattice.matrix)
    frac = np.mod(np.array(structure.frac_coords), 1.0)
    species = site_species(structure)                # occupancy-aware (ordered or not)

    emb_dict = load_embeddings(embedding, **embedding_kwargs)
    site_emb = structure_site_embeddings(structure, emb_dict)

    # crystal scale a0 = AMD(1), purely geometric (w_chem=0) so it stays a length
    aug_geom = build_augmented(structure.cart_coords, site_emb, 0.0)
    a0 = float(compute_amd(structure, aug_geom, 1, w_chem=0.0)[0])

    # crystal shape AMD_lambda(k)/a0
    aug = build_augmented(structure.cart_coords, site_emb, w_chem)
    amd = compute_amd(structure, aug, k, w_chem=w_chem)
    crystal_shape = amd / a0

    # supercell-safe lattice AMD via primitive-lattice recovery
    try:
        prim = primitive_lattice(cell, frac, species, tol=tol)
    except Exception:
        prim = cell  # fall back to the given cell if recovery fails
    amd_lat = lattice_amd(prim, k=k_lat)
    a0_lat = float(amd_lat[0])
    lattice_shape = amd_lat / a0_lat

    # optional composition blocks -------------------------------------
    crystal_shape_assign = None
    if w_assign is not None:
        aug_a = build_augmented(structure.cart_coords, site_emb, w_assign)
        crystal_shape_assign = compute_amd(structure, aug_a, k, w_chem=w_assign) / a0

    emb_moments = None
    if n_moments > 0:
        comp_dict = load_embeddings(comp_embedding, **embedding_kwargs)
        p = structure_site_embeddings(structure, comp_dict)[:, 0]  # (n,) 1-D key
        emb_moments = np.array([np.mean(p ** j) for j in range(1, n_moments + 1)],
                               float)

    comp_hist = None
    if z_histogram:
        hist = np.zeros(max_z)
        for st in structure:                     # occupancy-weighted (ordered: occ=1)
            for sp, occ in st.species.items():
                if sp.Z <= max_z:
                    hist[sp.Z - 1] += float(occ)
        comp_hist = hist / len(structure)        # occupancy fractions (intensive)

    chem_env = None
    if chem_env_sigmas is not None:
        # absolute-chemistry block: geometry-weighted neighbour moments of the
        # 1-D comp_embedding, breaking the antistructure (A<->B swap) blindness.
        comp_dict = load_embeddings(comp_embedding, **embedding_kwargs)
        p_env = structure_site_embeddings(structure, comp_dict)[:, 0]
        chem_env = chem_environment_moments(structure, p_env, a0,
                                            sigmas=chem_env_sigmas)

    rep = CrystalRep(
        a0=a0,
        crystal_shape=crystal_shape,
        a0_lat=a0_lat,
        lattice_shape=lattice_shape,
        species=species,
        w_chem=w_chem,
        crystal_shape_assign=crystal_shape_assign,
        emb_moments=emb_moments,
        comp_hist=comp_hist,
        chem_env=chem_env,
        chem_env_sigmas=list(chem_env_sigmas) if chem_env_sigmas is not None else None,
        w_assign=w_assign,
        comp_embedding=comp_embedding.name if n_moments > 0 else None,
    )

    if with_metadata:
        amd_rec = reciprocal_amd(prim, k=min(k, 50))
        rep.d_hkl = d_hkl_from_reciprocal_amd(amd_rec)

    return rep


def recover_n(
    rep: "CrystalRep",
    k_lo: int = 200,
    k_hi: Optional[int] = None,
) -> tuple[int, float]:
    """Recover the number of atoms ``n`` in the primitive cell from R alone, via
    the density relation ``(AMD_lat(k) / AMD(k))^3 -> n`` (paper Sec. 7).

    The crystal point set has number density ``n/V`` and the primitive lattice
    density ``1/V``; since an AMD grows as ``(3k / 4*pi*rho)^{1/3}``, the cubed
    ratio of the lattice block to the crystal block tends to ``n``. Convergence is
    slow and oscillatory, so a windowed average over ``k in [k_lo, k_hi]`` is used
    and rounded to the integer. Returns ``(n, raw_average)``.

    Requires the *geometric* crystal block (build R with ``w_chem=0``) and the
    blocks carried to large ``k`` (``k_hi`` up to ~500); raises if too few
    neighbours are available."""
    amd_c = rep.a0 * np.asarray(rep.crystal_shape, float)
    amd_l = rep.a0_lat * np.asarray(rep.lattice_shape, float)
    k = min(len(amd_c), len(amd_l))
    k_hi = k if k_hi is None else min(k_hi, k)
    if k_lo >= k_hi:
        raise ValueError(f"need k_hi ({k_hi}) > k_lo ({k_lo}); carry R to larger k "
                         f"(the density readout uses the window k in [k_lo, k_hi])")
    ratio3 = (amd_l[:k_hi] / amd_c[:k_hi]) ** 3
    raw = float(np.mean(ratio3[k_lo - 1:k_hi]))
    return int(round(raw)), raw


def representation_vector(
    structure: Structure,
    k: int = 100,
    *,
    w_chem: float = 0.0,
    embedding: Embedding = Embedding.PETTIFOR,
    k_lat: Optional[int] = None,
    w_assign: Optional[float] = None,
    n_moments: int = 0,
    comp_embedding: Embedding = Embedding.PETTIFOR,
    z_histogram: bool = False,
    max_z: int = 98,
    **embedding_kwargs: Any,
) -> np.ndarray:
    """The flat representation vector R = [a0, AMD_lambda/a0, a0_lat,
    AMD_lat/a0_lat] (length ``k + k_lat + 2``, i.e. ``2k + 2`` by default) for a
    structure, optionally followed by the composition blocks (``w_assign`` /
    ``n_moments`` / ``z_histogram``; see ``structure_to_rep``). Convenience wrapper
    around ``structure_to_rep(...).vector()``."""
    return structure_to_rep(
        structure, k, w_chem=w_chem, embedding=embedding, k_lat=k_lat,
        with_metadata=False, w_assign=w_assign, n_moments=n_moments,
        comp_embedding=comp_embedding, z_histogram=z_histogram, max_z=max_z,
        **embedding_kwargs,
    ).vector()


# ----------------------------------------------------------------------
# Composition decode: recover the species from R at a fixed geometry
# ----------------------------------------------------------------------
# Step 3 of the complete decode (lattice -> positions -> species). The chemistry
# in R is carried only through embedding *differences*, so it has no absolute
# anchor: an averaged/sorted chemical AMD alone cannot fix the species (a global
# shift/reflection of the embedding axis is invisible -- e.g. NaCl and LiF share
# every AMD). The two composition blocks remove this:
#   * emb_moments (mean-embedding + higher moments) is an *absolute* quantity that
#     fixes the gauge and pins the composition *multiset* (which elements, how
#     many) via Newton's identities;
#   * crystal_shape_assign (AMD at w_assign) depends on which species sits where,
#     so it fixes the *assignment* of that multiset to the recovered sites.
# So: moments -> multiset, then AMD_{w_assign} -> assignment.


def _multiset_from_moments(
    moments: np.ndarray,
    n: int,
    comp_embedding: Embedding = Embedding.PETTIFOR,
    **embedding_kwargs: Any,
) -> list:
    """Recover the composition multiset (n element symbols) from the raw moments
    ``mu_j = mean_i(p_i^j)`` of the 1-D composition embedding ``p``.

    The ``n`` per-site embedding values are the roots of the monic polynomial whose
    power sums are ``P_j = n * mu_j``; we get its coefficients from Newton's
    identities, solve, and snap each root to the nearest real element. Requires
    ``len(moments) >= n``."""
    moments = np.asarray(moments, float)
    if len(moments) < n:
        raise ValueError(f"need >= n={n} moments to recover the multiset, "
                         f"got {len(moments)}")
    P = n * moments[:n]                      # power sums P_1..P_n
    e = np.zeros(n + 1); e[0] = 1.0          # elementary symmetric polynomials
    for m in range(1, n + 1):                # Newton's identities
        s = sum((-1) ** (i - 1) * e[m - i] * P[i - 1] for i in range(1, m + 1))
        e[m] = s / m
    coeffs = np.array([(-1) ** j * e[j] for j in range(n + 1)])  # x^n - e1 x^..+..
    roots = np.sort(np.real(np.roots(coeffs)))

    comp_dict = load_embeddings(comp_embedding, **embedding_kwargs)
    syms = [s for s, v in comp_dict.items() if float(v[0]) > 0]   # drop the 0.0 bucket
    vals = np.array([float(comp_dict[s][0]) for s in syms])
    return [syms[int(np.argmin(np.abs(vals - r)))] for r in roots]


def recover_composition(
    target: CrystalRep,
    n: Optional[int] = None,
    comp_embedding: Embedding = Embedding.PETTIFOR,
    **embedding_kwargs: Any,
) -> list:
    """Recover the composition *multiset* (which elements, how many) from R's
    composition block, independent of the geometry.

    This is available *before* the motif is known, so an energy-assisted Stage-2
    search (MACE/CSP) can be run at the recovered composition. The species -> site
    *assignment* still comes from ``decode_species``. Returns ``n`` element symbols.

    Uses the ``comp_hist`` block if present -- an exact, robust ``round(comp_hist *
    n)`` that works for any composition (including high-multiplicity / clustered
    ones like Ni Ir6 Os) -- otherwise inverts the ``emb_moments`` (Newton's
    identities), which is ill-conditioned in those cases. ``n`` (atom count) is
    required for the histogram and defaults to the number of moments otherwise;
    supply it from ``recover_n`` when in doubt."""
    if target.comp_hist is not None:
        from pymatgen.core.periodic_table import Element
        if n is None:
            raise ValueError("need n for comp_hist recovery (e.g. from recover_n)")
        counts = np.round(np.asarray(target.comp_hist, float) * n).astype(int)
        multiset = []
        for z, c in enumerate(counts, start=1):
            multiset.extend([Element.from_Z(z).symbol] * int(c))
        return multiset
    if target.emb_moments is None:
        raise ValueError("target has no comp_hist or emb_moments; build R with "
                         "z_histogram=True or n_moments >= n")
    if n is None:
        n = len(target.emb_moments)
    return _multiset_from_moments(target.emb_moments, n, comp_embedding,
                                  **embedding_kwargs)


def recover_composition_amounts(target: CrystalRep, n: int, tol: float = 1e-3) -> dict:
    """Element -> total occupancy amount in the primitive cell, from the (possibly
    fractional) ``comp_hist`` block: ``amount = comp_hist_Z * n``. Unlike
    ``recover_composition`` this does *not* round to integers, so it supports partial
    occupancy (the amounts need not be whole numbers). Elements with fractional
    presence below ``tol`` are dropped. Used to seed the occupancy decode."""
    if target.comp_hist is None:
        raise ValueError("target has no comp_hist block (build R with z_histogram=True)")
    from pymatgen.core.periodic_table import Element
    h = np.asarray(target.comp_hist, float)
    return {Element.from_Z(z + 1).symbol: float(h[z] * n)
            for z in range(len(h)) if h[z] > tol}


def _distinct_labellings(multiset) -> int:
    import math
    from collections import Counter
    d = math.factorial(len(multiset))
    for v in Counter(multiset).values():
        d //= math.factorial(v)
    return d


def decode_species(
    cell: np.ndarray,
    frac_coords: np.ndarray,
    target: CrystalRep,
    *,
    k: int,
    embedding: Embedding = Embedding.PETTIFOR,
    comp_embedding: Embedding = Embedding.PETTIFOR,
    multiset: Optional[list] = None,
    method: str = "auto",
    max_enum: int = 20000,
    n_starts: int = 24,
    seed: int = 0,
    **embedding_kwargs: Any,
) -> tuple[list, float]:
    """Recover the species labels of a structure from its representation, given a
    fixed (already recovered) cell and fractional coordinates.

    This is step 3 of the complete decode. ``target`` must carry the assignment
    block ``crystal_shape_assign`` (built with ``w_assign``) plus a composition
    block (``comp_hist`` or ``emb_moments``). The multiset is read from that block
    (or supplied via ``multiset``), then the assignment minimising
    ``|| AMD_{w_assign}(candidate)/a0 - crystal_shape_assign ||`` is returned.

    ``method`` selects how the assignment is searched:
      * ``"enumerate"`` -- score every distinct labelling (exact; only feasible for
        small ``n``, as the count is ``n!/prod(mult!)``);
      * ``"search"`` -- multi-start pairwise-swap local descent (scales to large
        ``n``, where enumeration is infeasible);
      * ``"auto"`` (default) -- enumerate when the labelling count is
        ``<= max_enum``, otherwise search.
    ``n_starts`` / ``seed`` control the search. Returns ``(species, residual)``.
    """
    from pymatgen.core import Lattice

    if target.crystal_shape_assign is None:
        raise ValueError("target has no crystal_shape_assign block; build it with "
                         "structure_to_rep(..., w_assign=...) to decode assignment")
    frac = np.asarray(frac_coords, float)
    n = len(frac)
    w_assign = target.w_assign
    a0 = target.a0
    tgt = np.asarray(target.crystal_shape_assign, float)

    if multiset is None:
        multiset = recover_composition(target, n, comp_embedding, **embedding_kwargs)

    emb_dict = load_embeddings(embedding, **embedding_kwargs)
    lattice = Lattice(np.asarray(cell, float))

    # Absolute-chemistry tie-breaker: crystal_shape_assign is itself an augmented
    # AMD, so it is blind to a global species swap -- the true assignment and its
    # antistructure both score ~0 against it. When the target carries a chem_env
    # block we add its (swap-sensitive) residual, which is 0 for the true
    # assignment and > 0 for the antistructure, breaking the tie.
    use_chem_env = target.chem_env is not None
    if use_chem_env:
        comp_dict = load_embeddings(comp_embedding, **embedding_kwargs)
        tgt_env = np.asarray(target.chem_env, float)
        env_sigmas = target.chem_env_sigmas

    def residual(species) -> float:
        s = Structure(lattice, list(species), frac)
        se = structure_site_embeddings(s, emb_dict)
        aug = build_augmented(s.cart_coords, se, w_assign)
        r = float(np.linalg.norm(compute_amd(s, aug, k, w_chem=w_assign) / a0 - tgt))
        if use_chem_env:
            p_env = structure_site_embeddings(s, comp_dict)[:, 0]
            env = chem_environment_moments(s, p_env, a0, sigmas=env_sigmas)
            r = float(np.hypot(r, np.linalg.norm(env - tgt_env)))
        return r

    if method == "auto":
        method = "enumerate" if _distinct_labellings(multiset) <= max_enum else "search"

    if method == "enumerate":
        from itertools import permutations
        best_species, best_res = None, np.inf
        for perm in set(permutations(multiset)):
            r = residual(perm)
            if r < best_res:
                best_species, best_res = list(perm), r
        return best_species, best_res

    if method == "search":
        # multi-start pairwise-swap local descent (first-improvement), early-exiting
        # when an exact (residual ~ 0) assignment is found.
        rng = np.random.default_rng(seed)
        base = list(multiset)
        best_species, best_res = None, np.inf
        for _ in range(n_starts):
            lab = list(rng.permutation(base))
            r = residual(lab)
            improved = True
            while improved and r > 1e-9:
                improved = False
                for i in range(n):
                    for j in range(i + 1, n):
                        if lab[i] == lab[j]:
                            continue
                        lab[i], lab[j] = lab[j], lab[i]
                        r2 = residual(lab)
                        if r2 < r - 1e-12:
                            r = r2; improved = True
                        else:
                            lab[i], lab[j] = lab[j], lab[i]
            if r < best_res:
                best_species, best_res = list(lab), r
            if best_res < 1e-9:
                break
        return best_species, best_res

    raise ValueError(f"method must be 'auto', 'enumerate', or 'search', got {method!r}")

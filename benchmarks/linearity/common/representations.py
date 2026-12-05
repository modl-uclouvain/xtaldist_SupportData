#!/usr/bin/env python3
"""
Representation registry for the E9-E11 linearity experiments.

Every representation maps a pymatgen Structure to a dict of blocks
``{block_name: 1-D np.ndarray}``.  Late fusion returns its six blocks plus
``"total"``; baselines typically return a single block.  δ(x) is computed
generically over matching block names (see ``common.delta.compute_deltas``).

Registry
--------
late_fusion   : XTALDIST late-fusion R (default)
early_fusion  : XTALDIST early-fusion R
matrix_fingerprint : XTALDIST matrix fingerprint
geometric_amd : Pure crystal AMD (Widdowson et al.)
random        : deterministic random-embedding null; mirrors the late-fusion
                block dimensions so the null is computed per block on the
                identical (pair, x) grid.  Expected δ_null(x) ≈
                sqrt((1 + (1-x)^2 + x^2)/2), peaking at ~0.87 at x=0.5.
soap / soap_geo / soap_mu1nu1 / soap_mu2 / soap_mu2_z / soap_crossover
              : SOAP descriptor variants (dscribe)
coulomb_matrix / coulomb_matrix_sorted
              : Coulomb matrix baseline (dscribe)
roost_mpgap   : Roost composition-only GNN (MP gap pretrained), via MatterVial
roost_oqmd    : Roost composition-only GNN (OQMD Eform pretrained)
orb           : ORB v3 structural GNN with soft (occupancy-weighted) atom
                embeddings for disordered sites.
                Requires the orb_env conda env.

Baseline representations (geometric_amd, random, soap*, coulomb_matrix*,
roost*, orb) are thin adapters that delegate to ``xtaldist.baselines``.
The XTALDIST-specific representations (late_fusion, early_fusion,
matrix_fingerprint) are implemented here directly.

Rep objects are created lazily per process (loky worker) via ``get_rep()``
and cached in ``_CACHE``, so heavy models load once per worker.

Reps that benefit from batching (Roost reloads its checkpoint on every
``get_features`` call) set ``supports_batch = True`` and override
``blocks_batch``; the runner then batches all structures of a pair into a
single call.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger("representations")


# NOTE: _chem_amd_unit_cell has been promoted to the core library as
# xtaldist.representation._chem_amd_fixed_cell.  The experiment layer now
# delegates to the core via chem_sort_mode='fixed_cell'.


class BaseRep:
    """Interface: blocks(structure) -> {name: 1-D array}."""

    name = "base"
    supports_batch = False

    def blocks(self, structure) -> dict[str, np.ndarray]:
        raise NotImplementedError

    def blocks_batch(self, structures) -> list[dict[str, np.ndarray]]:
        return [self.blocks(s) for s in structures]

    def prepare_path(self, s_end0, s_end1) -> None:
        """Hook called before processing a path's endpoints.

        Override in subclasses that need consistent state across all
        x-values in a path (e.g. fixing the SOAP species set).
        """
        pass


class LateFusionRep(BaseRep):
    name = "late_fusion"

    def __init__(self, k: int, embedding: str = "MATTERVIAL",
                 pca_dim: int | None = None, chem_sort_mode: str = "off",
                 chem_sort_by_embedding: bool = False,
                 chem_sort_unit_cell: bool = False,
                 chem_sort_fixed_cell: bool = False,
                 embedding_composition: str | None = None,
                 nmf_dim: int | None = None,
                 descriptor: str = "global_mean"):
        self.k = k
        self.embedding_name = embedding
        self.pca_dim = pca_dim
        self.embedding_composition_name = embedding_composition
        self.nmf_dim = nmf_dim
        # Backward-compat aliases
        if chem_sort_fixed_cell:
            chem_sort_mode = "fixed_cell"
        elif chem_sort_unit_cell:
            chem_sort_mode = "fixed_cell"
        elif chem_sort_by_embedding:
            chem_sort_mode = "unrestricted"
        if chem_sort_mode not in ("off", "unrestricted", "fixed_cell"):
            raise ValueError(
                f"chem_sort_mode must be off/unrestricted/fixed_cell, "
                f"got {chem_sort_mode!r}")
        self.chem_sort_mode = chem_sort_mode
        self.descriptor = descriptor

    def blocks(self, structure) -> dict[str, np.ndarray]:
        from xtaldist.representation import structure_to_rep_late_fusion
        from xtaldist.embeddings import Embedding

        emb = Embedding[self.embedding_name]
        emb_kwargs = {"descriptor": self.descriptor}
        if self.pca_dim is not None:
            emb_kwargs["pca_dim"] = self.pca_dim

        # Separate composition embedding
        if self.embedding_composition_name is not None:
            emb_comp = Embedding[self.embedding_composition_name]
            comp_kwargs = {"descriptor": self.descriptor}
            if self.nmf_dim is not None:
                comp_kwargs["nmf_dim"] = self.nmf_dim
        else:
            emb_comp = emb
            comp_kwargs = None

        rep = structure_to_rep_late_fusion(
            structure, k=self.k, embedding=emb, embedding_composition=emb_comp,
            sigmas=[],
            chem_sort_mode=self.chem_sort_mode,
            geo_multiplicity_average=True,
            embedding_composition_kwargs=comp_kwargs,
            **emb_kwargs)

        lc_ratio = rep.lc_geo / rep.lc_lat if rep.lc_lat != 0 else 0.0
        return {
            "lc_geo": np.array([rep.lc_geo], float),
            "geo_shape": np.asarray(rep.geo_shape, float),
            "chem": np.asarray(rep.chem_embedding_dists, float),
            "lc_lat": np.array([rep.lc_lat], float),
            "lat_shape": np.asarray(rep.lat_shape, float),
            "lc_ratio": np.array([lc_ratio], float),
            "composition": np.asarray(rep.composition_descriptor, float),
            "total": np.asarray(rep.vector(), float),
        }


class EarlyFusionRep(BaseRep):
    """The metric representation R with early fusion (w_chem=0.5).

    Uses structure_to_rep from the core library, which builds the augmented
    AMD by concatenating scaled spatial and chemical coordinates before
    neighbour selection.  The R vector is [a0, crystal_shape, a0_lat,
    lattice_shape] of length k + k_lat + 2.

    Blocks returned for delta computation:
        lc_geo    : [a0]              (crystal scale)
        geo_shape : crystal_shape     (augmented AMD / a0, k elements)
        lc_lat    : [a0_lat]          (lattice scale)
        lat_shape : lattice_shape     (lattice AMD / a0_lat, k elements)
        total     : full R vector
    """

    name = "early_fusion"

    def __init__(self, k: int, embedding: str = "MATTERVIAL",
                 pca_dim: int | None = None,
                 w_chem: float = 0.5,
                 descriptor: str = "global_mean",
                 **_unused):
        self.k = k
        self.embedding_name = embedding
        self.pca_dim = pca_dim
        self.w_chem = w_chem
        self.descriptor = descriptor

    def blocks(self, structure) -> dict[str, np.ndarray]:
        from xtaldist.representation import structure_to_rep
        from xtaldist.embeddings import Embedding

        emb = Embedding[self.embedding_name]
        emb_kwargs = {"descriptor": self.descriptor}
        if self.pca_dim is not None:
            emb_kwargs["pca_dim"] = self.pca_dim

        rep = structure_to_rep(
            structure, k=self.k, w_chem=self.w_chem,
            embedding=emb, normalization="a0",
            **emb_kwargs)

        return {
            "lc_geo": np.array([rep.a0], float),
            "geo_shape": np.asarray(rep.crystal_shape, float),
            "lc_lat": np.array([rep.a0_lat], float),
            "lat_shape": np.asarray(rep.lattice_shape, float),
            "total": np.asarray(rep.vector(), float),
        }


class MatrixFingerprintRep(BaseRep):
    """Matrix fingerprint representation with separable geo/chem blocks.

    Uses compute_amd_matrix_fingerprint_raw from the core library to get
    the raw (G, C) components, then applies w_chem scaling via
    combine_matrix_fingerprint.  The blocks are returned separately so
    that per-block delta(x) can be computed.

    Blocks returned for delta computation:
        geo   : (k,) spatial-distance column (scaled by sqrt(1-w_chem))
        chem  : (k*d,) flattened chemical embedding columns (scaled by sqrt(w_chem/d))
        total : (k*(d+1),) full flattened matrix
    """

    name = "matrix_fingerprint"

    def __init__(self, k: int, embedding: str = "MATTERVIAL_PCA",
                 pca_dim: int | None = None, w_chem: float = 0.5,
                 descriptor: str = "global_mean", **_unused):
        self.k = k
        self.embedding_name = embedding
        self.pca_dim = pca_dim
        self.w_chem = w_chem
        self.descriptor = descriptor
        self._emb_dict = None

    def _load_embeddings(self):
        if self._emb_dict is None:
            from xtaldist.embeddings import Embedding, load_embeddings
            emb = Embedding[self.embedding_name]
            kwargs = {"descriptor": self.descriptor}
            if self.pca_dim is not None:
                kwargs["pca_dim"] = self.pca_dim
            self._emb_dict = load_embeddings(emb, **kwargs)
        return self._emb_dict

    def blocks(self, structure) -> dict[str, np.ndarray]:
        from xtaldist.io import structure_site_embeddings
        from xtaldist.fusion import (
            compute_amd_matrix_fingerprint_raw,
            combine_matrix_fingerprint,
        )

        emb_dict = self._load_embeddings()
        site_emb = structure_site_embeddings(structure, emb_dict)
        G, C = compute_amd_matrix_fingerprint_raw(structure, site_emb, self.k)
        M = combine_matrix_fingerprint(G, C, self.w_chem)

        return {
            "geo": M[:, 0].copy(),
            "chem": M[:, 1:].ravel().copy(),
            "total": M.ravel().copy(),
        }


# ---------------------------------------------------------------------------
# Baseline representations now live in xtaldist.baselines.
# These thin wrappers preserve the BaseRep interface for the linearity runner
# while delegating all computation to the shared package.
# ---------------------------------------------------------------------------

class _BaselineAdapter(BaseRep):
    """Adapts a xtaldist.baselines BaseBaselineRep to the BaseRep interface."""

    def __init__(self, baseline_name: str, k: int, **kwargs):
        from xtaldist.baselines import get_baseline
        self.name = baseline_name
        self.k = k
        self._inner = get_baseline(baseline_name, k=k, **kwargs)

    def blocks(self, structure) -> dict[str, np.ndarray]:
        return self._inner.blocks(structure)

    def blocks_batch(self, structures) -> list[dict[str, np.ndarray]]:
        return self._inner.blocks_batch(structures)

    def prepare_path(self, s_end0, s_end1) -> None:
        self._inner.prepare_path(s_end0, s_end1)

    @property
    def supports_batch(self) -> bool:
        return self._inner.supports_batch


class RandomNullRep(_BaselineAdapter):
    def __init__(self, k: int, **_unused):
        super().__init__("random", k)


class RoostRep(_BaselineAdapter):
    supports_batch = True

    def __init__(self, model_type: str, **_unused):
        super().__init__(f"roost_{model_type}", k=0, model_type=model_type)


class OrbRep(_BaselineAdapter):
    def __init__(self, k: int, **_unused):
        super().__init__("orb", k)


class GeometricAmdRep(_BaselineAdapter):
    def __init__(self, k: int, **_unused):
        super().__init__("geometric_amd", k)


class SoapRep(_BaselineAdapter):
    def __init__(self, k: int, chemistry: bool = True,
                 compression: str = "off", **kwargs):
        super().__init__(
            "soap" if chemistry and compression == "off"
            else f"soap_{compression}" if chemistry
            else "soap_geo",
            k=k, chemistry=chemistry, compression=compression, **kwargs,
        )


class CoulombMatrixRep(_BaselineAdapter):
    def __init__(self, k: int, n_atoms_max: int = 20,
                 permutation: str = "eigenspectrum", **_unused):
        name = "coulomb_matrix" if permutation == "eigenspectrum" else "coulomb_matrix_sorted"
        super().__init__(name, k, n_atoms_max=n_atoms_max, permutation=permutation)


_REGISTRY = {
    "late_fusion": lambda k, **kwargs: LateFusionRep(k, **kwargs),
    "early_fusion": lambda k, **kwargs: EarlyFusionRep(k, **kwargs),
    "matrix_fingerprint": lambda k, **kwargs: MatrixFingerprintRep(k, **kwargs),
    "geometric_amd": lambda k, **kwargs: GeometricAmdRep(k, **kwargs),
    # SOAP variants: full (off), compressed, geometry-only
    "soap": lambda k, **kwargs: SoapRep(k, chemistry=True, compression="off", **kwargs),
    "soap_geo": lambda k, **kwargs: SoapRep(k, chemistry=False, compression="off", **kwargs),
    "soap_mu1nu1": lambda k, **kwargs: SoapRep(k, chemistry=True, compression="mu1nu1", **kwargs),
    "soap_mu2": lambda k, **kwargs: SoapRep(k, chemistry=True, compression="mu2", **kwargs),
    "soap_mu2_z":        lambda k, **kwargs: SoapRep(k, chemistry=True, compression="mu2_z", **kwargs),
    "soap_crossover": lambda k, **kwargs: SoapRep(k, chemistry=True, compression="crossover", **kwargs),
    "coulomb_matrix": lambda k, **kwargs: CoulombMatrixRep(k, permutation="eigenspectrum", **kwargs),
    "coulomb_matrix_sorted": lambda k, **kwargs: CoulombMatrixRep(k, permutation="sorted_l2", **kwargs),
    "random": lambda k, **kwargs: RandomNullRep(k),
    "roost_mpgap": lambda k, **kwargs: RoostRep("mpgap"),
    "roost_oqmd": lambda k, **kwargs: RoostRep("oqmd_eform"),
    "orb": lambda k, **kwargs: OrbRep(k),
}

REPRESENTATION_NAMES = list(_REGISTRY)

_CACHE: dict[tuple[str, int, frozenset], BaseRep] = {}


def get_rep(name: str, k: int, **kwargs) -> BaseRep:
    """Lazy per-process factory — each loky worker builds/loads the rep once."""
    if name not in _REGISTRY:
        raise ValueError(
            f"Unknown representation '{name}'. Choices: {REPRESENTATION_NAMES}")
    key = (name, k, frozenset(sorted(kwargs.items())))
    if key not in _CACHE:
        _CACHE[key] = _REGISTRY[name](k, **kwargs)
    return _CACHE[key]

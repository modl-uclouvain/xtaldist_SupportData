"""AAMD / R descriptors for the novelty-distance benchmarks.

Two objects are produced per structure:

1. The R block tuple ``(s, AMD_lambda(k)/s, a_lat, AMD_lat(k)/a_lat,
   g_Pettifor)`` computed exactly as in
   ``xtaldist.representation.structure_to_rep`` (Eq. R of the paper)
   but accepting an arbitrary element-embedding dict (the T5 benchmark
   uses the 832-d ``global_mean_embeddings.h5`` vectors).  The Gaussian
   antistructure block uses the modified-Pettifor 1-D embedding at the
   a0 scale, as defined in Eq. gaussian.
2. ``f_R`` — a flat feature vector ``[log s, shape, log a_lat,
   lat_shape, g]`` (length 2k+2+5) for use inside Euclidean OT
   couplings. Log scales turn uniform dilation into a translation,
   matching the paper's scale/shape decomposition.  The Gaussian dims
   are detector values, not graded coordinates, and are kept raw.
3. ``r_distance`` — the componentwise L-infinity metric on the R tuple
   with log-scale blocks, used as OT ground cost / NN distance.
"""

from __future__ import annotations

import logging
from pathlib import Path

import h5py
import numpy as np
from joblib import Parallel, delayed
from pymatgen.core import Structure

from xtaldist.amd import compute_amd
from xtaldist.augmented import build_augmented
from xtaldist.core import characteristic_length
from xtaldist.embeddings import Embedding, load_embeddings
from xtaldist.gaussian import compute_gaussian_block
from xtaldist.io import structure_site_embeddings
from xtaldist.lattice import lattice_amd, primitive_lattice

from .paths import DATA_DIR, STATIC_EMB_H5

logger = logging.getLogger(__name__)

N_GAUSS = 5  # DEFAULT_SIGMAS expansion, 1-D Pettifor embedding
GAUSS_DIR = DATA_DIR / "gauss_cache"
_PETTIFOR: dict[str, np.ndarray] | None = None


def _pettifor() -> dict[str, np.ndarray]:
    global _PETTIFOR
    if _PETTIFOR is None:
        _PETTIFOR = load_embeddings(Embedding.PETTIFOR)
    return _PETTIFOR


def gauss_feature(structure: Structure, a0: float) -> np.ndarray:
    """a0-scaled g_Pettifor(5-sigma) block of the canonical R tuple."""
    site_p = structure_site_embeddings(structure, _pettifor())
    return compute_gaussian_block(structure, site_p, a0)


def append_gauss(rows: np.ndarray, ok: np.ndarray, name: str, k: int = 50
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Return the faithful 5-block R vector for cached f_R rows.

    ``rows``/``ok`` are aligned positionally with the structure list the
    named gauss_cache entry was built on.  ``rows`` may be the legacy
    ``2k+2`` vector (Gaussian appended from the sidecar) or a fresh
    ``2k+2+5`` vector (``r_descriptor`` already emits the a0 block, kept
    as-is).  Returns the ``2k+7`` vector and the joint validity mask.
    """
    if rows.shape[1] == 2 * k + 2 + N_GAUSS:
        return rows, ok & np.isfinite(rows).all(1)
    d = np.load(GAUSS_DIR / f"{name}.npz")
    g, gok = d["rows"], d["ok"]
    if len(g) != len(rows):
        raise ValueError(
            f"gauss_cache/{name} has {len(g)} rows vs {len(rows)} f_R "
            "rows — the f_R cache was featurized on a different "
            "structure list; refeaturize rather than merging")
    joint = ok & gok & np.isfinite(g).all(1)
    return np.hstack([rows, g]), joint


def load_rext(name: str) -> tuple[np.ndarray, np.ndarray]:
    """rext_cache rows with the faithful a0-scaled Gaussian block.

    The library ``structure_to_rext`` computes the Gaussian at the
    lc characteristic length, while Eq. gaussian anchors the kernel to
    a0; the last five dims are replaced by the gauss_cache sidecar so
    the scored Rext matches the paper definition.
    """
    rd = np.load(DATA_DIR / "rext_cache" / f"{name}.npz")
    r, ok = rd["rows"].copy(), rd["ok"]
    d = np.load(GAUSS_DIR / f"{name}.npz")
    r[:, -N_GAUSS:] = d["rows"]
    joint = ok & d["ok"] & np.isfinite(d["rows"]).all(1)
    return r, joint


def reucl_z(rows: np.ndarray, mu: np.ndarray, sd: np.ndarray
            ) -> np.ndarray:
    """Mixed R_eucl scaling: z-score the graded dims, Gaussian raw."""
    return np.hstack([(rows[:, :-N_GAUSS] - mu) / sd,
                      rows[:, -N_GAUSS:]])


def load_static_embeddings(path: Path = STATIC_EMB_H5) -> dict[str, np.ndarray]:
    """832-d static elemental embeddings used by the T5 benchmarks."""
    out: dict[str, np.ndarray] = {}
    with h5py.File(path, "r") as f:
        for sym in f["elements"].keys():
            out[sym] = np.asarray(f["elements"][sym][:])
    return out


def r_descriptor(
    structure: Structure,
    emb_dict: dict[str, np.ndarray],
    k: int = 50,
    w_chem: float = 0.5,
    scale: str = "a0",
    tol: float = 1e-4,
) -> dict:
    """R block tuple for one structure.

    Parameters
    ----------
    structure : pymatgen Structure (used as given; the point set is what matters)
    emb_dict  : element-symbol -> embedding vector (static embeddings)
    k         : neighbour order for both AMD blocks
    w_chem    : chemical weight lambda in [0, 1]
    scale     : "a0" (AMD(1), pure geometry) or "lc" ((V/n)^(1/3))
    tol       : coincidence tolerance for primitive-lattice recovery

    Returns dict with keys a0, crystal_shape (k,), a0_lat, lattice_shape (k,).
    """
    if scale not in ("a0", "lc"):
        raise ValueError(f"scale must be 'a0' or 'lc', got {scale!r}")

    site_emb = structure_site_embeddings(structure, emb_dict)

    # crystal scale (pure geometry, independent of w_chem)
    aug_geom = build_augmented(structure.cart_coords, site_emb, 0.0)
    a0 = float(compute_amd(structure, aug_geom, 1, w_chem=0.0)[0])

    # chemically-augmented crystal shape
    aug = build_augmented(structure.cart_coords, site_emb, w_chem)
    amd = compute_amd(structure, aug, k, w_chem=w_chem)

    # supercell-safe lattice AMD on the recovered primitive lattice
    cell = np.asarray(structure.lattice.matrix, float)
    frac = np.mod(np.asarray(structure.frac_coords, float), 1.0)
    species = [
        site.specie.symbol if len(site.species) == 1
        else str(max(site.species, key=site.species.get))
        for site in structure
    ]
    try:
        prim = primitive_lattice(cell, frac, species, tol=tol)
    except Exception:
        prim = cell
    amd_lat = lattice_amd(prim, k=k)
    a0_lat = float(amd_lat[0])

    if scale == "a0":
        s_crystal, s_lat = a0, a0_lat
    else:
        s_crystal = characteristic_length(structure)
        s_lat = float(np.abs(np.linalg.det(prim)) ** (1.0 / 3.0))

    # Gaussian antistructure block (Eq. gaussian; a0 scale in both
    # conventions — the paper fixes the kernel width to the
    # nearest-neighbour length, not the convention scale)
    gaussian = gauss_feature(structure, a0)

    return {
        "a0": s_crystal,
        "crystal_shape": amd / s_crystal,
        "a0_lat": s_lat,
        "lattice_shape": amd_lat / s_lat,
        "gaussian": gaussian,
    }


def f_r_vector(rep: dict) -> np.ndarray:
    """Flat feature vector [log s, shape, log a_lat, lat_shape, g] (2k+7)."""
    return np.concatenate([
        [np.log(rep["a0"])],
        np.asarray(rep["crystal_shape"], float),
        [np.log(rep["a0_lat"])],
        np.asarray(rep["lattice_shape"], float),
        np.asarray(rep.get("gaussian", np.zeros(N_GAUSS)), float),
    ])


def r_distance(rep1: dict, rep2: dict) -> float:
    """Componentwise L-infinity distance on the R tuple (log-scale blocks)."""
    g1 = rep1.get("gaussian", np.zeros(N_GAUSS))
    g2 = rep2.get("gaussian", np.zeros(N_GAUSS))
    return float(max(
        abs(np.log(rep1["a0"]) - np.log(rep2["a0"])),
        np.max(np.abs(rep1["crystal_shape"] - rep2["crystal_shape"])),
        abs(np.log(rep1["a0_lat"]) - np.log(rep2["a0_lat"])),
        np.max(np.abs(rep1["lattice_shape"] - rep2["lattice_shape"])),
        np.max(np.abs(g1 - g2)),
    ))


def r_feature_matrix(
    structures: list[Structure],
    emb_dict: dict[str, np.ndarray],
    k: int = 50,
    w_chem: float = 0.5,
    scale: str = "a0",
    n_jobs: int = -1,
    return_reps: bool = False,
) -> np.ndarray | tuple[np.ndarray, list[dict | None]]:
    """f_R features for a list of structures (parallel).

    Returns (n, 2k+2) array; rows are NaN where featurization failed.
    With ``return_reps=True`` also returns the per-structure block dicts
    (None on failure) so callers can use the exact metric.
    """
    def _one(s):
        try:
            return r_descriptor(s, emb_dict, k=k, w_chem=w_chem, scale=scale)
        except Exception as exc:  # keep pipeline total; report later
            logger.debug("r_descriptor failed: %s", exc)
            return None

    reps = Parallel(n_jobs=n_jobs)(delayed(_one)(s) for s in structures)
    dim = 2 * k + 2 + N_GAUSS
    feats = np.full((len(reps), dim), np.nan)
    for i, rep in enumerate(reps):
        if rep is not None:
            feats[i] = f_r_vector(rep)
    n_bad = sum(r is None for r in reps)
    if n_bad:
        logger.warning("r_feature_matrix: %d/%d structures failed", n_bad, len(reps))
    return (feats, reps) if return_reps else feats


def r_cost_matrix(
    reps_a: list[dict | None],
    reps_b: list[dict | None],
) -> np.ndarray:
    """Exact pairwise R metric on block dicts -> (len(a), len(b)) matrix.

    NaN where either descriptor failed.
    """
    cost = np.full((len(reps_a), len(reps_b)), np.nan)
    for i, ra in enumerate(reps_a):
        if ra is None:
            continue
        for j, rb in enumerate(reps_b):
            if rb is not None:
                cost[i, j] = r_distance(ra, rb)
    return cost

"""cSUN (Negishi et al.) distance building blocks.

Replicates the published definitions:

- d_elm : Element Mover's Distance on the 1D Pettifor scale, equal to
          the city-block distance between the cumulative sums of
          ElMD's ``petti_vector`` (121-d composition histogram on the
          modified Pettifor scale).  Verified to machine precision
          against ``ElMD.elmd``.
- d_am  : L-inf distance between pure-geometry AMD(100) vectors
          (xtalmet's ``_get_emb_d_elmd_amd`` default k=100).
- each distance is normalised to [0, 1] as d = d'/(1 + d')
- d_elm+am = w_elm*d_elm + w_am*d_am; the paper computes the weights
  from the std of pairwise distances on MP-20 test data and reports
  w_elm ~ 0.78, w_am ~ 0.22.  ``elmd_am_weights`` recomputes them.

Structures are featurised independently of the f_R/GNN caches, so an
``ok`` mask is returned and intersected with the other featurisers'
masks by the caller.
"""

from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed
from scipy.spatial.distance import cdist

from xtaldist.amd import compute_amd
from xtaldist.augmented import build_augmented

K_AMD = 100


def petti_cumsum(structure) -> np.ndarray:
    """121-d cumulative composition vector on the Pettifor scale."""
    from ElMD import ElMD  # local import: heavy for loky workers
    return np.cumsum(np.asarray(ElMD(structure.composition.reduced_formula)
                                .petti_vector, float))


def amd100(structure) -> np.ndarray:
    """Pure-geometry AMD(100) — w_chem=0 makes the embedding columns inert."""
    aug = build_augmented(np.asarray(structure.cart_coords, float),
                          np.zeros((len(structure), 1)), 0.0)
    return compute_amd(structure, aug, K_AMD, w_chem=0.0)


def csun_vectors(structures, n_jobs: int = 8):
    """(petti_cs (n,121), amd (n,100), ok (n,)) — ok=False where either
    featurisation failed."""
    def _one(s):
        try:
            return petti_cumsum(s), amd100(s)
        except Exception:
            return None
    reps = Parallel(n_jobs=n_jobs)(delayed(_one)(s) for s in structures)
    pet = np.full((len(reps), 121), np.nan)
    amd = np.full((len(reps), K_AMD), np.nan)
    ok = np.zeros(len(reps), bool)
    for i, r in enumerate(reps):
        if r is not None:
            pet[i], amd[i], ok[i] = r[0], r[1], True
    return pet, amd, ok


def norm01(cost: np.ndarray) -> np.ndarray:
    """cSUN normalisation d = d'/(1 + d')."""
    return cost / (1.0 + cost)


def elm_cost(pa: np.ndarray, pb: np.ndarray, chunk: int = 512) -> np.ndarray:
    out = np.empty((len(pa), len(pb)))
    for i0 in range(0, len(pa), chunk):
        out[i0:i0 + chunk] = cdist(pa[i0:i0 + chunk], pb, "cityblock")
    return out


def am_cost(aa: np.ndarray, ab: np.ndarray, chunk: int = 512) -> np.ndarray:
    out = np.empty((len(aa), len(ab)))
    for i0 in range(0, len(aa), chunk):
        out[i0:i0 + chunk] = cdist(aa[i0:i0 + chunk], ab, "chebyshev")
    return out


def elmd_am_weights(pet: np.ndarray, amd: np.ndarray,
                    n: int = 4000, seed: int = 0) -> tuple[float, float]:
    """w_elm = sigma_am / (sigma_elm + sigma_am), sigma on the
    *normalised* pairwise distances, per Negishi et al. (they report
    ~0.78 / 0.22 on MP-20 test)."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(pet), min(n, len(pet)), replace=False)
    iu = np.triu_indices(len(idx), 1)
    s_elm = norm01(elm_cost(pet[idx], pet[idx]))[iu].std()
    s_am = norm01(am_cost(amd[idx], amd[idx]))[iu].std()
    return float(s_am / (s_elm + s_am)), float(s_elm / (s_elm + s_am))


def elmam_cost(e_raw: np.ndarray, a_raw: np.ndarray,
               w_elm: float, w_am: float) -> np.ndarray:
    return w_elm * norm01(e_raw) + w_am * norm01(a_raw)


def novelty(cost: np.ndarray) -> float:
    """cSUN N — mean distance to nearest reference member."""
    return float(cost.min(axis=1).mean())


def uniqueness(cost_self: np.ndarray) -> float:
    """cSUN U — mean pairwise distance within the set."""
    iu = np.triu_indices(cost_self.shape[0], 1)
    return float(cost_self[iu].mean())

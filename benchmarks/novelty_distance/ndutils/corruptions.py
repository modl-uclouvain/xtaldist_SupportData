"""Corruption generators replicating the TNovD/CFTD test batteries.

- train_leak      : replace a fraction of "generated" structures with
                    (rotated/translated) training copies -> memorization
- gaussian_noise  : iid wrapped noise on fractional coordinates -> quality
- lattice_shear   : uniform strain of the cell matrix -> quality
- substitute      : random / in-group / Pettifor-neighbour replacement
                    -> chemical quality + memorization probes
- make_supercell  : supercell multiplicities from the TNovD paper
- isometry        : rigid rotation + translation -> invariance check
"""

from __future__ import annotations

import json

import numpy as np
from pymatgen.core import Element, Structure
from pymatgen.core.operations import SymmOp

from .paths import PETTIFOR_JSON

# periodic-table group membership (Z = 1..92), built once
_GROUP_MEMBERS: dict = {}
for _e in Element:
    if _e.Z <= 92:
        _GROUP_MEMBERS.setdefault(_e.group, []).append(_e)

SUPERCELL_SCALES = [
    (1, 1, 2), (1, 2, 1), (2, 1, 1), (2, 1, 2),
    (1, 2, 2), (2, 2, 1), (2, 2, 2), (1, 1, 2),
]


def load_pettifor_scale(path=PETTIFOR_JSON) -> dict[str, float]:
    with open(path) as f:
        return json.load(f)


def pettifor_neighbors(
    elem: str,
    scale: dict[str, float],
    allowed: set[str],
    next_nearest: bool = False,
) -> list[str]:
    """Nearest (or next-nearest) allowed neighbours of elem on the
    modified Pettifor scale — same semantics as CFTD's helper."""
    if elem not in scale or elem not in allowed:
        return []
    ordered = sorted(scale.keys(), key=lambda e: scale[e])
    idx = ordered.index(elem)
    step = 2 if next_nearest else 1
    cands = []
    for off in (-step, step):
        j = idx + off
        if 0 <= j < len(ordered) and ordered[j] in allowed:
            cands.append(ordered[j])
    return cands


def isometry(structure: Structure, rng: np.random.Generator) -> Structure:
    """Random rigid rotation + fractional translation."""
    s = structure.copy()
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    s.apply_operation(
        SymmOp.from_rotation_and_translation(rotation_matrix=q, translation_vec=rng.random(3))
    )
    return s


def gaussian_noise(
    structure: Structure, sigma: float, rng: np.random.Generator
) -> Structure:
    """Wrapped zero-mean Gaussian noise on fractional coordinates."""
    frac = np.asarray(structure.frac_coords, float)
    noisy = (frac + rng.normal(0.0, sigma, frac.shape)) % 1.0
    return Structure(
        lattice=structure.lattice,
        species=[site.specie.symbol for site in structure.sites],
        coords=noisy,
        coords_are_cartesian=False,
    )


def lattice_shear(structure: Structure, magnitude: float, rng: np.random.Generator) -> Structure:
    """Random symmetric strain scaled by ``magnitude`` (small values)."""
    e = rng.normal(size=(3, 3))
    e = (e + e.T) / 2.0
    e /= (np.linalg.norm(e) + 1e-12)
    strain = np.eye(3) + magnitude * e
    s = structure.copy()
    s.lattice = type(s.lattice)(np.asarray(s.lattice.matrix) @ strain)
    return s


def substitute(
    structure: Structure,
    prob: float,
    rng: np.random.Generator,
    mode: str = "random",
    pettifor_scale: dict[str, float] | None = None,
    allowed: set[str] | None = None,
    nn_prob: float = 0.1,
    nnn_prob: float = 0.05,
) -> Structure:
    """Species substitution.

    mode:
      "random"   — each site replaced with probability ``prob`` by a
                   uniform random element of the periodic table (1..92).
      "group"    — same, but restricted to the same periodic-table group.
      "pettifor" — per *element* (not per site): replace all sites of an
                   element by a nearest (p=nn_prob) or next-nearest
                   (p=nnn_prob) Pettifor-scale neighbour. Mirrors the
                   CFTD augmentation family.

    ``allowed`` restricts the candidate pool in every mode.  For
    "random"/"group" pass the set of elements the downstream featuriser
    can embed (the static-embedding vocabulary) so substituted rows do
    not silently drop out of scoring; for "pettifor" it additionally
    mirrors the CFTD restriction to dataset-present elements.
    """
    new_species = [site.specie.symbol for site in structure.sites]
    if mode == "pettifor":
        assert pettifor_scale is not None, "pettifor_scale required"
        allowed = allowed or set(pettifor_scale.keys())
        elems = set(new_species)
        mapping = {}
        # `prob` (the corruption level) scales the CFTD-style per-element
        # substitution odds; NN swaps are twice as likely as NNN swaps.
        p_nn = prob * nn_prob / (nn_prob + nnn_prob) if (nn_prob + nnn_prob) else prob
        p_nnn = prob * nnn_prob / (nn_prob + nnn_prob) if (nn_prob + nnn_prob) else 0.0
        for el in elems:
            if el not in pettifor_scale:
                continue
            r = rng.random()
            if r < p_nn:
                cands = pettifor_neighbors(el, pettifor_scale, allowed, next_nearest=False)
            elif r < p_nn + p_nnn:
                cands = pettifor_neighbors(el, pettifor_scale, allowed, next_nearest=True)
            else:
                continue
            if cands:
                mapping[el] = cands[int(rng.integers(len(cands)))]
        new_species = [mapping.get(sp, sp) for sp in new_species]
    else:
        for i, sp in enumerate(new_species):
            if rng.random() >= prob:
                continue
            if mode == "group":
                cands = [e.symbol for e in _GROUP_MEMBERS.get(Element(sp).group, ())
                         if e.symbol != sp
                         and (allowed is None or e.symbol in allowed)]
                if cands:
                    new_species[i] = cands[int(rng.integers(len(cands)))]
            elif mode == "random":
                if allowed is None:
                    new_species[i] = Element.from_Z(int(rng.integers(1, 93))).symbol
                else:
                    pool = sorted(allowed)
                    new_species[i] = pool[int(rng.integers(len(pool)))]
            else:
                raise ValueError(f"unknown substitution mode {mode!r}")
    return Structure(
        lattice=structure.lattice,
        species=new_species,
        coords=np.asarray(structure.frac_coords, float),
    )


def make_supercell(
    structure: Structure, rng: np.random.Generator
) -> Structure:
    """Random supercell from the TNovD multiplicity set."""
    s = structure.copy()
    s.make_supercell(list(SUPERCELL_SCALES[int(rng.integers(len(SUPERCELL_SCALES)))]))
    return s


def train_leak(
    generated: list[Structure],
    train_pool: list[Structure],
    frac: float,
    rng: np.random.Generator,
    augment: bool = True,
) -> list[Structure]:
    """Replace ``frac`` of generated items with (augmented) train copies."""
    n_leak = int(round(frac * len(generated)))
    out = list(generated)
    idx = rng.choice(len(out), size=n_leak, replace=False) if n_leak else []
    src = rng.choice(len(train_pool), size=n_leak, replace=True) if n_leak else []
    for i, j in zip(idx, src):
        s = train_pool[j]
        out[i] = isometry(s, rng) if augment else s
    return out

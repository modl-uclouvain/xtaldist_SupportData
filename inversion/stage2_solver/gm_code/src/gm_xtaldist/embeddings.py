"""
Elemental embedding loaders.

Each loader returns a dict mapping element symbol -> 1D numpy array.
The embedding dimension d depends on the choice:
  PETTIFOR     d=1   (modified Pettifor number, normalised to [0, 1])
  SUBSTITUTION d=98  (ICSD co-occurrence matrix, rows on the unit sphere)
  MATTERVIAL   d=varies (GNN latent space from pretrained MEGNet)
"""

from enum import Enum
from functools import lru_cache
from pathlib import Path
import json
import numpy as np

_DATA = Path(__file__).parent.parent.parent / "data"


class Embedding(Enum):
    PETTIFOR = "pettifor"
    SUBSTITUTION = "substitution"
    MATTERVIAL = "mattervial"


def load_embeddings(embedding: Embedding, **kwargs) -> dict[str, np.ndarray]:
    if embedding is Embedding.PETTIFOR:
        return _pettifor()
    if embedding is Embedding.SUBSTITUTION:
        return _substitution()
    if embedding is Embedding.MATTERVIAL:
        return _mattervial(**kwargs)
    raise ValueError(f"Unknown embedding: {embedding}")


@lru_cache(maxsize=1)
def _pettifor() -> dict[str, np.ndarray]:
    with open(_DATA / "mod_petti.json") as f:
        raw: dict[str, float] = json.load(f)
    # Exclude isotope labels that are not chemical element symbols
    valid = {k: v for k, v in raw.items() if k not in ("D", "T")}
    max_val = float(max(valid.values()))
    return {sym: np.array([val / max_val], dtype=np.float64) for sym, val in valid.items()}


@lru_cache(maxsize=1)
def _substitution() -> dict[str, np.ndarray]:
    from ase.atom import Atom

    dat = np.loadtxt(_DATA / "substitution.dat")[1:99, 1:99]
    counts = np.loadtxt(_DATA / "substitution.dat.element_count")[1:99]

    # Restore diagonal (self-substitution counts were separated)
    dat += counts * np.eye(dat.shape[0])

    # L2-normalise rows
    norms = np.linalg.norm(dat, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    dat /= norms

    # Compensate for ICSD off-diagonal underestimation
    dat = dat**0.5
    norms = np.linalg.norm(dat, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    dat /= norms

    # Elements in rows are ordered by atomic number 1..98
    return {Atom(i).symbol: dat[i - 1] for i in range(1, 99)}


def _mattervial(descriptor: str = "l-MM_v1") -> dict[str, np.ndarray]:
    """
    Extract per-element embeddings from a pretrained MEGNet model via MatterVial.
    Requires `pip install mattervial`.

    The embedding of each element is taken from a single-atom structure so that
    the result is purely elemental (no structural context). This is an approximation:
    MatterVial models are trained on full structures and the single-atom latent vector
    carries limited chemical information on its own. Prefer SUBSTITUTION for most uses.
    """
    try:
        from mattervial import DescriptorMEGNetFeaturizer
    except ImportError as exc:
        raise ImportError("MatterVial embedding requires `pip install mattervial`") from exc

    from pymatgen.core import Structure, Lattice
    import pandas as pd

    featurizer = DescriptorMEGNetFeaturizer(base_descriptor=descriptor)

    # Build a minimal cubic structure for each element (a=5Å, one atom)
    symbols = [
        "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
        "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
        "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
        "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
        "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
        "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
        "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
        "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
        "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
        "Pa", "U", "Np", "Pu",
    ]
    lattice = Lattice.cubic(5.0)
    structures = pd.Series(
        [Structure(lattice, [sym], [[0, 0, 0]]) for sym in symbols]
    )
    features = featurizer.get_features(structures)
    return {sym: features[i] for i, sym in enumerate(symbols)}

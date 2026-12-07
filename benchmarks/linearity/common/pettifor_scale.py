#!/usr/bin/env python3
"""
Modified Pettifor chemical scale (Glawe, Sanna, Gross & Marques,
New J. Phys. 18, 093011 (2016), table 1, "Pm" column).

Data-mined 1-D ordering of the elements such that chemically substitutable
elements (in the sense of "A can replace B and keep the same structure
type in ICSD") are close on the scale.  Used here to build the E11ext
chemical-substitution path: for a chosen Pettifor *distance* d, each site's
element is replaced by the element d steps away on the scale.

The scale is loaded from XTALDIST's ``data/mod_petti.json`` to avoid
duplicating the element ordering.
"""

from __future__ import annotations

import json
from pathlib import Path

_HERE = Path(__file__).resolve().parent
from xtaldist.embeddings import DATA_DIR as _XTALDIST_DATA_DIR  # package element tables
_XTALDIST_DATA = _XTALDIST_DATA_DIR / "mod_petti.json"


def _load_pettifor() -> tuple[list[str], dict[str, int], dict[int, str]]:
    """Load the modified Pettifor scale from XTALDIST's mod_petti.json.

    Returns (ordered_elements, pettifor_number, pettifor_element) where
    pettifor_number maps symbol -> 1-indexed position and pettifor_element
    is the reverse mapping.
    """
    with open(_XTALDIST_DATA) as f:
        raw: dict[str, float] = json.load(f)

    # Exclude isotope labels (D, T) and superheavy elements with value 0
    # (Rf, Db, ... Og) -- only He has value 0 and is valid.
    valid = {k: v for k, v in raw.items()
             if k not in ("D", "T") and not (v == 0 and k != "He")}

    # Sort by value (0-indexed) to get the ordered element list
    ordered = sorted(valid, key=lambda k: valid[k])

    # 1-indexed mappings (matching the original convention)
    pettifor_number = {el: i + 1 for i, el in enumerate(ordered)}
    pettifor_element = {i + 1: el for i, el in enumerate(ordered)}
    return ordered, pettifor_number, pettifor_element


_ORDER, PETTIFOR_NUMBER, PETTIFOR_ELEMENT = _load_pettifor()
N_ELEMENTS = len(_ORDER)


def pettifor_distance(el_a: str, el_b: str) -> int:
    """Absolute difference in Pettifor-scale position between two elements."""
    return abs(PETTIFOR_NUMBER[el_a] - PETTIFOR_NUMBER[el_b])


def substitute_at_distance(el: str, d: int, direction: int = 1) -> str | None:
    """Return the element exactly ``d`` steps away from ``el`` on the scale.

    ``direction`` is +1 (higher position) or -1 (lower position). If the
    target position falls outside [1, N_ELEMENTS], returns None (caller
    should try the other direction, or skip this (el, d) pair).
    """
    n = PETTIFOR_NUMBER[el] + direction * d
    if n < 1 or n > N_ELEMENTS:
        return None
    return PETTIFOR_ELEMENT[n]


def nearest_valid_substitute(el: str, d: int) -> str | None:
    """Prefer +d; fall back to -d if +d runs off the end of the scale.

    Returns None only if both directions are out of range (only possible
    very close to either end of the 103-element scale with large d).
    """
    sub = substitute_at_distance(el, d, direction=1)
    if sub is not None:
        return sub
    return substitute_at_distance(el, d, direction=-1)

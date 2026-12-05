"""Unit tests of latent/site_harden.py (site hardening of decoded structures, 2026-12-01).
Run (orb_env): python -m pytest inversion/tests/test_site_harden.py -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "latent"))
from site_harden import assert_passthrough, candidates, select  # noqa: E402

ROW1 = Path("/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/latent/"
            "results_flow_t0.4_final_search/00/cifs/row1_best.cif")


def species(s):
    return [str(x.specie) for x in s]


def test_ordered_passthrough():
    s = Structure(Lattice.cubic(4.1), ["Cs", "Cl"], [[0, 0, 0], [.5, .5, .5]])
    h = assert_passthrough(s)
    assert h is s


def test_two_site_clear_split():
    s = Structure(Lattice.hexagonal(2.86, 4.57), [{"Ir": .0355, "Os": .9645}, {"Ir": .967, "Os": .033}],
                  [[2 / 3, 1 / 3, .5], [0, 0, 0]])
    c, info = candidates(s)
    assert info["status"] == "hardened" and info["n_candidates"] == 1 and info["rounding_naive"]
    h = c[select(c, "occupancy")]["structure"]
    assert species(h) == ["Os", "Ir"]
    assert np.array_equal(h.frac_coords, s.frac_coords) and np.array_equal(h.lattice.matrix, s.lattice.matrix)


def test_fifty_fifty_symmetric_pair():
    """Two equivalent 50/50 sites: CdSn is reached (not Cd2), and the two orderings are one crystal."""
    s = Structure(Lattice.cubic(3.0), [{"Cd": .5, "Sn": .5}] * 2, [[0, 0, 0], [.5, .5, .5]])
    c, info = candidates(s)
    assert info["n_candidates"] == 1 and c[0]["composition"] == {"Cd": 1, "Sn": 1}
    assert info["worst_site_max_occ"] == pytest.approx(.5)


def test_composition_rounding_and_counts():
    """Four sites, composition A 2.9 B 1.1 -> A3B1; the B goes to the site with most B."""
    occ = [{"Na": .9, "K": .1}, {"Na": .5, "K": .5}, {"Na": .8, "K": .2}, {"Na": .7, "K": .3}]
    s = Structure(Lattice.cubic(7.0), occ, [[0, 0, 0], [.5, 0, 0], [0, .5, .1], [.1, .2, .5]])
    c, info = candidates(s)
    assert info["max_dev"] == pytest.approx(.1) and info["within_tol"] is False
    h = c[select(c, "occupancy")]["structure"]
    assert h.composition.as_dict() == {"Na": 3, "K": 1} and species(h)[1] == "K"


def test_residual_selector_and_ties():
    s = Structure(Lattice.cubic(7.0), [{"Na": 2 / 3, "K": 1 / 3}] * 3, [[0, 0, 0], [.3, .1, .2], [.7, .45, .05]])
    c, info = candidates(s)
    assert info["n_candidates"] == 3  # K on each of three sites not related by a framework symmetry
    assert c[select(c, "residual", [1.0, 0.5, 0.7])] is c[1]
    assert c[select(c, "residual", [1.0, np.nan, 1.0])] is c[select(c, "occupancy")]
    i = select(c, "occupancy")  # equal occupancy: smallest atomic-number sequence (Na before K)
    assert species(c[i]["structure"]) == ["Na", "Na", "K"]


def test_cap():
    n = 10
    s = Structure(Lattice.cubic(20.0), [{"Na": .5, "K": .5}] * n, np.random.default_rng(0).random((n, 3)))
    c, info = candidates(s, cap=5)
    assert len(c) == 5 and info["capped"]


@pytest.mark.skipif(not ROW1.exists(), reason="decoded CIF not available")
def test_row1_example():
    sys.path.insert(0, str(ROW1.parents[3]))
    from l2_analyse import read_cif
    s = read_cif(ROW1)
    assert not s.is_ordered
    c, info = candidates(s)
    h = c[select(c, "occupancy")]["structure"]
    assert h.is_ordered and h.composition.as_dict() == {"Ir": 1, "Os": 1}
    assert [max(site.species, key=site.species.get).symbol for site in s] == species(h)


def test_solid_solution_quarter_supercell():
    """latent/site_solid_solution.py: rounding to 1/D (D <= 5), at most 5 copies, exact counts, dispersion."""
    from pymatgen.core import Element
    from site_solid_solution import round_site, ss_candidates
    r = round_site({Element("Na"): .6, Element("K"): .4}, 2)
    assert {str(k): v for k, v in r.items()} == {"Na": .5, "K": .5}
    r = round_site({Element("Zn"): 2 / 3, Element("Au"): 1 / 3}, 4)
    assert {str(k): v for k, v in r.items()} == {"Zn": .75, "Au": .25}
    # thirds -> 3 copies; fifths -> 5 copies; a near-half prefers 2 copies over a marginally better 5
    s3 = Structure(Lattice.cubic(3.0), [{"Zn": .66, "Au": .34}, "Cl"], [[0, 0, 0], [.5, .5, .5]])
    x3, i3 = ss_candidates(s3)
    assert i3["d"] == 3 and x3[0].composition.as_dict() == {"Zn": 2, "Au": 1, "Cl": 3}
    s5 = Structure(Lattice.cubic(3.0), [{"Zn": .8, "Au": .2}, "Cl"], [[0, 0, 0], [.5, .5, .5]])
    x5, i5 = ss_candidates(s5)
    assert i5["d"] == 5 and len(x5[0]) == 10 and x5[0].composition.as_dict() == {"Zn": 4, "Au": 1, "Cl": 5}
    s2h = Structure(Lattice.cubic(3.0), [{"Zn": .52, "Au": .48}, "Cl"], [[0, 0, 0], [.5, .5, .5]])
    assert ss_candidates(s2h)[1]["d"] == 2
    # half-half on two sites -> 2 copies, CdSn, ordered
    s = Structure(Lattice.cubic(3.0), [{"Cd": .5, "Sn": .5}] * 2, [[0, 0, 0], [.5, .5, .5]])
    st, info = ss_candidates(s)
    assert len(st) == 1 and st[0].is_ordered and info["d"] == 2
    assert st[0].composition.reduced_formula == "CdSn"
    # quarter occupancy -> 4 copies, exact counts, far-apart minority atoms, same result on a second call
    s = Structure(Lattice.cubic(3.0), [{"Na": .75, "K": .25}, "Cl"], [[0, 0, 0], [.5, .5, .5]])
    st, info = ss_candidates(s)
    x = st[0]
    assert info["d"] == 4 and len(x) == 8 and x.composition.as_dict() == {"Na": 3, "K": 1, "Cl": 4}
    assert ss_candidates(s)[0][0] == x
    # two inequivalent sites sharing K: the second K goes to the copy farthest from the first
    s2 = Structure(Lattice.orthorhombic(3.0, 3.2, 3.4), [{"Na": .5, "K": .5}, {"Cl": .5, "K": .5}],
                   [[0, 0, 0], [.5, .5, .5]])
    y, info = ss_candidates(s2)
    y = y[0]
    assert info["d"] == 2 and y.composition.as_dict() == {"Na": 1, "K": 2, "Cl": 1}
    k = [i for i, site in enumerate(y) if site.specie.symbol == "K"]
    alt = [i for i, site in enumerate(y) if site.specie.symbol == "Cl"]
    assert y.get_distance(k[0], k[1]) >= y.get_distance(k[0], alt[0]) - 1e-9
    o = Structure(Lattice.cubic(4.1), ["Cs", "Cl"], [[0, 0, 0], [.5, .5, .5]])
    assert ss_candidates(o)[0][0] is o

"""Solid-solution ordering of a decoded structure with mixed sites (v6 SI variant; revised 2026-12-02).

A decoded structure whose sites carry fractional occupancies is read as a solid solution and replaced by one ordered
supercell. Deterministic and blind (no ground truth, no training data, no enumeration); lattice and fractional
coordinates of the decoded cell are kept.

1. Rounding. For each denominator D = 1..5 the occupancies of every site are rounded to multiples of 1/D (largest
   remainder, so every site sums to 1); the smallest D whose largest deviation is within TIE (0.02) of the best D is
   taken, so halves, thirds, quarters and fifths are all available and smaller cells are preferred when they fit as
   well. D and the largest deviation are recorded.
2. Primitive cell of the rounded structure (pymatgen get_primitive_structure, which compares species and occupancies).
3. Supercell size d = least common multiple of the denominators that remain after rounding (1, 2, 3, 4 or 5; a D = 4
   rounding with only halves gives d = 2), so at most 5 copies of the cell. Shape: among the diagonal supercells of
   size d (dx1x1 and permutations; for d = 4 also 2x2x1 and permutations), the one whose Niggli-reduced lattice has the
   longest shortest vector (the most isotropic one); ties go to the first in that fixed list.
4. Assignment. Every original site has d copies, filled with exact counts (occupancy x d). The majority species of a
   site is the one with the largest count (ties: lowest atomic number). For every other species, in order of atomic
   number, and every site in index order, its atoms are placed one at a time on the free copy farthest (shortest
   periodic distance) from the atoms of the same species already placed anywhere in the supercell; ties go to the
   lowest copy index, and the first atom of a species goes to the first free copy. The majority species fills the rest.
   This is a greedy farthest-point rule: deterministic, close to the most dispersed arrangement at these sizes, and a
   convention (it favours dispersed, rocksalt-like or layered orderings), not an energy criterion.
Structures whose supercell would exceed MAX_ATOMS (60 = 5 x 12) are recorded as failed (decodes with more sites
than the requested N). One candidate per structure; the caller scores it with the decoder's chem residual and relaxes it as in the criterion.
The previous enumlib implementation (up to 100 orderings, 2-minute timeout) was replaced on 2026-12-02: pymatgen
converted every enumerated ordering into a Structure before keeping 100 (17,127 for a 4-site cell), and enumlib timed
out or failed on 55% of the mixed-site decodes.
"""
from __future__ import annotations

from fractions import Fraction
from itertools import product

import numpy as np

MAX_DEN, TIE, MAX_ATOMS, CAP, K_ENERGY = 5, 0.02, 60, 1, 1
SHAPES = {d: [(d, 1, 1), (1, d, 1), (1, 1, d)] for d in (1, 2, 3, 5)}
SHAPES[1] = [(1, 1, 1)]
SHAPES[4] = [(4, 1, 1), (1, 4, 1), (1, 1, 4), (2, 2, 1), (2, 1, 2), (1, 2, 2)]


def round_site(occ, d):
    """Occupancy dict -> multiples of 1/d summing to 1 (largest remainder); zero entries dropped."""
    els = sorted(occ, key=lambda e: (e.Z, str(e)))
    x = np.array([occ[e] for e in els]) / sum(occ.values()) * d
    n = np.floor(x + 1e-9)
    rest = int(round(d - n.sum()))
    if rest > 0:
        n[np.argsort(-(x - n), kind="stable")[:rest]] += 1
    return {e: k / d for e, k in zip(els, n) if k > 0}


def _shape(lattice, d):
    from pymatgen.core import Lattice
    best = None
    for sh in SHAPES[d]:
        m = Lattice(lattice.matrix * np.array(sh)[:, None]).get_niggli_reduced_lattice()
        short = min(m.abc)
        if best is None or short > best[0] + 1e-6:
            best = (short, sh)
    return best[1]


def ss_candidates(s, cap=CAP):
    """(list with one ordered structure or empty, info). Ordered input -> ([s], status ordered)."""
    from pymatgen.core import Lattice, Structure
    if s.is_ordered:
        return [s], {"status": "ordered"}
    def _dev(r):
        return max(abs(site.species.get(e, 0.0) - v) for site, rs in zip(s, r)
                   for e, v in list(rs.items()) + [(e, 0.0) for e in site.species if e not in rs])
    trials = [(D, [round_site(dict(site.species), D) for site in s]) for D in range(1, MAX_DEN + 1)]
    devs = [_dev(r) for _, r in trials]
    D, r = next(t for t, dv in zip(trials, devs) if dv <= min(devs) + TIE)
    dev = devs[D - 1]
    rs = Structure(s.lattice, r, s.frac_coords)
    info = dict(n_sites=len(s), D=D, max_dev=float(dev), n_mixed_after_rounding=int(sum(len(x) > 1 for x in r)))
    if rs.is_ordered:
        return [rs], dict(info, status="ordered_after_rounding", d=1)
    p = rs.get_primitive_structure()
    d = int(np.lcm.reduce([Fraction(v).limit_denominator(MAX_DEN).denominator
                           for site in p for v in site.species.values()]))
    if d * len(p) > MAX_ATOMS:
        return [], dict(info, status="failed", reason=f"{d * len(p)} atoms > {MAX_ATOMS}", d=d, n_prim=len(p))
    sh = _shape(p.lattice, d)
    latt = Lattice(p.lattice.matrix * np.array(sh)[:, None])
    shifts = np.array(list(product(*(range(n) for n in sh))), float)
    copies, frac = [], []  # copies[i] = indices (in the supercell) of the d copies of primitive site i
    for site in p:
        idx = []
        for t in shifts:
            idx.append(len(frac))
            frac.append((site.frac_coords + t) / np.array(sh))
        copies.append(idx)
    frac = np.array(frac)
    dist = latt.get_all_distances(frac, frac)
    label = [None] * len(frac)
    counts = [{e: int(round(v * d)) for e, v in site.species.items()} for site in p]
    major = [min(c, key=lambda e: (-c[e], e.Z)) for c in counts]
    placed = {}
    for e in sorted({e for c in counts for e in c}, key=lambda e: e.Z):
        for i, c in enumerate(counts):
            if e not in c or e == major[i]:
                continue
            for _ in range(c[e]):
                free = [j for j in copies[i] if label[j] is None]
                own = placed.get(e, [])
                j = free[0] if not own else max(free, key=lambda j: (dist[j, own].min(), -j))
                label[j] = e
                placed.setdefault(e, []).append(j)
    for i, idx in enumerate(copies):
        for j in idx:
            if label[j] is None:
                label[j] = major[i]
    out = Structure(latt, label, frac)
    assert out.is_ordered and len(out) == d * len(p)
    return [out], dict(info, status="ordered_supercell", d=d, shape=list(sh), n_prim=len(p), n_atoms=len(out))

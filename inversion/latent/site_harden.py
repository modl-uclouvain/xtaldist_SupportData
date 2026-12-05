"""Site hardening of a decoded structure with fractional site occupancies (v6, 2026-12-01).

The species-transport head of the decoder writes soft occupancies on each site, so a decoded structure can be
disordered (Structure.is_ordered False) although its total composition is close to integers. Hardening gives every
site one species. It uses only the decoded structure and, for the residual selector, the sampled vector (no ground
truth, no training data). Lattice and fractional coordinates are kept as decoded.

1. Sites. Every site receives one species, chosen among the species with occupancy > 0 on it. Symmetry orbits of
   the decoded structure (SpacegroupAnalyzer, symprec 0.1) are recorded (n_orbits) but not imposed: equal soft
   occupancies make the disordered structure more symmetric than any ordering of it (two 50/50 Cd/Sn sites form one
   orbit of 2, so CdSn would be unreachable), and orderings related by a framework symmetry are merged in step 3.
2. Integer composition. Candidate integer compositions n have sum_e n_e equal to the number of sites and
   n_e in {floor c_e, ceil c_e}; they are ranked by the L1 distance sum_e |n_e - c_e| to the decoded composition c,
   and the closest level with at least one ordering is used (all its compositions if several tie). When plain
   rounding of c preserves the atom count it is the unique closest one (rounding_naive True). max_dev =
   max_e |n_e - c_e| of the best candidate is recorded and compared with TOL (within_tol). If no level has an
   ordering, the sample stays a failure (status failed).
3. Candidates. The orderings (site -> species) with these compositions are enumerated best-first by the total
   occupancy received, sum_k p_k(e_k) (exact A* search with an admissible bound). Orderings related by a symmetry
   operation of the site framework (all sites of one species, symprec 0.1) are the same crystal; only the first,
   best, of each class is kept. At most CAP candidates are kept, and the search stops after MAX_EXPAND nodes;
   capped True records either truncation.
4. Selection (pluggable, blind).
     occupancy  largest occupancy received; ties (within 1e-9) by the lexicographically smallest atomic-number
                sequence over the sites
     residual   smallest residual against the sampled vector, computed by the caller with the decoder's own
                selection score (eval_pipeline_pruned._compute_amd_chem_loss); ties by occupancy, then as above
An ordered structure is returned unchanged (the same object, asserted bitwise identical).
"""
from __future__ import annotations

import numpy as np

TOL = 0.05  # max |n_e - c_e| per element for "within tolerance"
SYMPREC = 0.1
CAP = 64
MAX_EXPAND = 200000  # search nodes per structure; beyond it the candidate list is truncated (capped True)
SELECTORS = ("occupancy", "residual")


def orbits(s):
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    try:
        eq = SpacegroupAnalyzer(s, symprec=SYMPREC).get_symmetrized_structure().equivalent_indices
        assert sorted(i for o in eq for i in o) == list(range(len(s)))
        return [list(o) for o in eq], True
    except Exception:
        return [[i] for i in range(len(s))], False


def framework_perms(s):
    """Site permutations induced by the symmetry operations of the framework (all sites one species)."""
    from pymatgen.core import Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    sk = Structure(s.lattice, ["Si"] * len(s), s.frac_coords)
    try:
        ops = SpacegroupAnalyzer(sk, symprec=SYMPREC).get_symmetry_operations(cartesian=False)
    except Exception:
        return []
    f = s.frac_coords
    perms = []
    for op in ops:
        g = op.operate_multi(f)
        d = g[:, None, :] - f[None, :, :]
        d -= np.round(d)
        dist = np.linalg.norm(d @ s.lattice.matrix, axis=2)
        p = dist.argmin(1)
        if dist[np.arange(len(s)), p].max() < SYMPREC and len(set(p)) == len(s):
            perms.append(p)
    return perms


def _canon(e, inv):
    """Lexicographically smallest image of ordering e under the framework operations (inv: inverse permutations,
    identity included)."""
    img = np.asarray(e)[inv]
    return img[np.lexsort(img.T[::-1])[0]].tobytes()


def _compositions(c, P):
    """Integer compositions with sum = number of sites, each n_e in {floor c_e, ceil c_e} (the L1-minimal set under
    the sum constraint), grouped by L1 distance in increasing order."""
    import itertools
    N = P.shape[0]
    fl = np.floor(c + 1e-9).astype(int)
    opts = [sorted({int(f), int(np.ceil(x - 1e-9))}) for f, x in zip(fl, c)]
    by = {}
    for n in itertools.product(*opts):
        if sum(n) == N:
            by.setdefault(round(float(np.abs(np.array(n) - c).sum()), 9), []).append(np.array(n))
    return [by[k] for k in sorted(by)]


def _search(P, allowed, comps, perms, cap, max_expand):
    """Best-first (A*) enumeration of orderings site -> species with counts in comps, by decreasing occupancy
    received sum_k P[k, e_k]. The bound adds, for every remaining site, its largest occupancy among species with
    remaining count, so leaves come out in exact decreasing order. One ordering per framework-symmetry class (the
    first, i.e. the best) is kept."""
    import heapq
    K, E = P.shape
    best = np.where(allowed, P, -np.inf)
    heap, seen, out, nexp = [], set(), [], 0
    inv = np.array([np.arange(K)] + [np.argsort(p) for p in perms])

    def bound(k, rem):
        if k == K:
            return 0.0
        ok = rem > 0
        if not ok.any():
            return -np.inf
        return float(best[k:, ok].max(1).sum())
    for n in comps:
        heapq.heappush(heap, (-bound(0, n), 0, (), tuple(n)))
    while heap and len(out) < cap:
        nexp += 1
        if nexp > max_expand:
            return out, True
        negf, negd, seq, rem = heapq.heappop(heap)
        k = len(seq)
        if k == K:
            key = _canon(seq, inv)
            if key not in seen:
                seen.add(key)
                out.append((seq, -negf))
            continue
        acc = float(sum(P[i, e] for i, e in enumerate(seq)))
        rem = np.array(rem)
        for e in range(E):
            if not allowed[k, e] or rem[e] == 0:
                continue
            r2 = rem.copy()
            r2[e] -= 1
            if any(r2[x] > allowed[k + 1:, x].sum() for x in range(E)):  # remaining count cannot be placed
                continue
            f = acc + P[k, e] + bound(k + 1, r2)
            if np.isfinite(f):
                heapq.heappush(heap, (-f, -(k + 1), seq + (e,), tuple(r2)))
    return out, bool(heap) and len(out) >= cap


def candidates(s, cap=CAP, max_expand=MAX_EXPAND):
    """(list of candidate dicts {structure, occ, zseq, composition}, info). Ordered input -> one candidate, the input
    object itself, status ordered."""
    from pymatgen.core import Structure
    if s.is_ordered:
        return [dict(structure=s, occ=1.0, zseq=tuple(x.specie.Z for x in s))], {"status": "ordered"}
    orbs, sym_ok = orbits(s)
    els = sorted({sp for site in s for sp in site.species}, key=lambda x: (x.Z, str(x)))
    P = np.array([[site.species.get(sp, 0.0) for sp in els] for site in s])
    c = P.sum(0)
    top = np.sort(P, 1)[:, ::-1]
    info = dict(n_sites=len(s), n_orbits=len(orbs), sym_ok=sym_ok, n_species_raw=len(els),
                orbit_mults=sorted((len(o) for o in orbs), reverse=True),
                worst_site_max_occ=float(top[:, 0].min()),  # 0.5 = a 50/50 site
                worst_site_margin=float((top[:, 0] - (top[:, 1] if top.shape[1] > 1 else 0)).min()),
                composition_raw={str(e): float(v) for e, v in zip(els, c)})
    perms = framework_perms(s)
    res, capped, comps = [], False, []
    for level in _compositions(c, P):  # the closest L1 level with at least one ordering
        res, capped = _search(P, P > 0, level, perms, cap, max_expand)
        if res:
            comps = level
            break
    if not res:
        return [], dict(info, status="failed", n_candidates=0, n_framework_ops=len(perms))
    out = []
    for seq, occ in res:
        spec = [els[e] for e in seq]
        h = Structure(s.lattice, spec, s.frac_coords)
        assert np.array_equal(h.frac_coords, s.frac_coords) and np.array_equal(h.lattice.matrix, s.lattice.matrix)
        n = np.bincount(seq, minlength=len(els))
        out.append(dict(structure=h, occ=float(occ / len(s)), zseq=tuple(sp.Z for sp in spec),
                        composition={str(e): int(v) for e, v in zip(els, n) if v}))
    used = {tuple(sorted(o["composition"].items())) for o in out}
    dev = np.abs(np.array([out[0]["composition"].get(str(e), 0) for e in els]) - c)
    info.update(status="hardened", n_candidates=len(out), capped=capped, n_compositions=len(used),
                n_compositions_l1min=len(comps), n_framework_ops=len(perms), l1_dev=float(dev.sum()),
                max_dev=float(dev.max()), within_tol=bool(dev.max() <= TOL),
                rounding_naive=bool(len(comps) == 1 and np.array_equal(comps[0], np.rint(c))))
    return out, info


def select(cands, selector, residuals=None):
    """Index of the selected candidate. residuals: list of floats aligned with cands (selector 'residual')."""
    occ_key = lambda i: (-round(cands[i]["occ"], 9), cands[i]["zseq"])
    if selector == "occupancy":
        return min(range(len(cands)), key=occ_key)
    if selector == "residual":
        r = [np.inf if not np.isfinite(v) else v for v in residuals]
        return min(range(len(cands)), key=lambda i: (round(r[i], 12), *occ_key(i)))
    raise ValueError(selector)


def assert_passthrough(s):
    """Hardening leaves an ordered structure bitwise identical."""
    cands, info = candidates(s)
    h = cands[select(cands, "occupancy")]["structure"]
    assert info["status"] == "ordered" and h is s
    assert np.array_equal(h.lattice.matrix, s.lattice.matrix) and np.array_equal(h.frac_coords, s.frac_coords)
    assert [str(x.specie) for x in h] == [str(x.specie) for x in s]
    return h

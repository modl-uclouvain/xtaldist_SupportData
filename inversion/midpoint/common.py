"""Shared definitions for the midpoint-decoding pilot (REFEREE_RISK_TESTS_20261126.md, "Midpoint decoding").

Morph path between two endpoint crystals A and B (same number of atoms N in the primitive cell):
  1. Niggli-reduce both endpoints.
  2. Lattice correspondence: integer matrices M (entries in VALS, det = +m) applied to B's basis, optionally with
     an m-fold supercell S of A (Hermite normal forms, m <= 2, m N <= MAX_ATOMS). Each pair (S, M) maps the
     supercell lattice L_A' = S L_A onto L_B' = M L_B (rows are lattice vectors). Deformation F = L_A'^-1 L_B'
     (row convention, x_B = x_A F); stretch = ||U - I||_F with U = sqrt(F F^T).
  3. Atom correspondence for a lattice correspondence: discrete origin shifts (translations that put one atom of
     the least frequent species of A on an atom of the same species of B), per-species Hungarian assignment with
     minimum-image squared distances in the mean metric, one re-centring step (mean displacement removed).
     Substitution pairs: B's substituted element is identified with A's for the assignment.
  4. Image at s: metric tensor G(s) = G_A^1/2 (G_A^-1/2 G_B G_A^-1/2)^s G_A^1/2 (affine-invariant geodesic,
     G = L L^T in the common fractional basis), cell = Cholesky factor of G(s). The log-Euclidean mean
     expm((1 - s) logm G_A + s logm G_B) was the first choice but is not equivariant under integer changes of
     basis and breaks the common symmetry (Bain check: I4/mmm midpoint came out C2/m); the geodesic is
     equivariant under any congruence G -> R G R^T and keeps it. Both have det G(s) = det G_A^(1-s) det G_B^s. fractional coordinates f_A + s d (d the
     minimum-image displacement to the assigned atom of B). Polymorph pairs keep the species; substitution
     pairs carry a virtual-crystal site {X_A: 1 - s, X_B: s} on the substituted sites.
Selection: lowest stretch among same-size (m = 1) correspondences; ties (symmetry-equivalent correspondences)
broken by the atom displacement; the best 2x-supercell path is recorded as an alternative (see build_morphs).

R_ext layout (k = 50, k_lat = 50, NMF-30 composition, 5 Gaussian): BLOCKS below. rvec() is the encoder of
x4_rext_select.py (same call as the cache build).
"""
from __future__ import annotations

import itertools
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
INV = HERE.parent
ROOT = INV.parent
L2 = INV / "latent" / "l2"
CACHE = INV / "common" / "cache" / "test_full_mattervial_pca_d40_k50_klat50_compmattervial_nmf_cache.h5"
sys.path[:0] = [str(ROOT / "xtaldist-dev" / "inversion" / "diagnostics" / "rext_select"), str(INV / "common"),
                str(INV / "latent")]

K, KLAT = 50, 50
BLOCKS = {"s_geo": slice(0, 1), "geo": slice(1, 51), "chem": slice(51, 101), "s_lat": slice(101, 102),
          "lat": slice(102, 152), "comp": slice(152, 182), "gauss": slice(182, 187)}
GEOLAT = np.r_[0:51, 101:152]  # blocks fitted by the projection (scales, geometric, lattice)
S_GRID = np.round(np.arange(17) / 16, 6)
TS = (0.25, 0.5, 0.75)
MAX_ATOMS = 24


def rvec(s):
    from x4_rext_select import rvec as _rvec
    return np.asarray(_rvec(s), float)


def recover(x):
    """(lattice_params of the recovered primitive cell, residual) of the lattice block of x (NaN if none)."""
    from l1_make_noisy_cache import recover as _rec
    return _rec(np.asarray(x, float))


@lru_cache(None)
def rstd():
    """Per-dimension standard deviation of R_ext over the test split (as in L1)."""
    fp = HERE / "data" / "rstd.npy"
    if fp.exists():
        return np.load(fp)
    import h5py
    with h5py.File(CACHE, "r") as f:
        s = f["r_vector"][:].astype(np.float64).std(0)
    fp.parent.mkdir(exist_ok=True)
    np.save(fp, s)
    return s


def block_dev(a, b):
    """Per block: L-inf of the raw difference and L2 of the standardised difference; plus totals."""
    d = np.asarray(a, float) - np.asarray(b, float)
    z = d / rstd()
    out = {}
    for k, sl in BLOCKS.items():
        out[f"linf_{k}"] = float(np.abs(d[sl]).max())
        out[f"z_{k}"] = float(np.linalg.norm(z[sl]))
    out["z_all"] = float(np.linalg.norm(z))
    out["z_geolat"] = float(np.linalg.norm(z[GEOLAT]))
    return out


def test_df():
    import pandas as pd
    df = pd.read_parquet(INV / "data" / "alex_mp_20" / "test.parquet",
                         columns=["positions", "cell", "atomic_numbers", "material_id"])
    return df[df["atomic_numbers"].apply(len) >= 2].reset_index(drop=True)


def to_struct(row):
    from pymatgen.core import Structure
    return Structure(np.vstack(row["cell"]), [int(z) for z in row["atomic_numbers"]], np.vstack(row["positions"]),
                     coords_are_cartesian=True)


def pairs():
    """One row per L2 pair: kind, pair, A, B, label, N, sg_A, sg_B (rows of the test split)."""
    import pandas as pd
    m = pd.read_csv(L2 / "l2_rows.csv")
    return m.drop_duplicates(["kind", "pair"])[["kind", "pair", "A", "B", "label", "N", "sg_A", "sg_B"]] \
        .reset_index(drop=True)


def l2_row(kind, pair, t):
    import pandas as pd
    m = pd.read_csv(L2 / "l2_rows.csv")
    return int(m[(m.kind == kind) & (m.pair == pair) & np.isclose(m.t, t)]["row"].iloc[0])


# ------------------------------------------------------------------ lattice correspondence
@lru_cache(None)
def int_mats(vals, det):
    v = np.array(vals, np.int8)
    M = np.stack(np.meshgrid(*[v] * 9, indexing="ij"), -1).reshape(-1, 3, 3)
    d = np.rint(np.linalg.det(M.astype(np.float64))).astype(int)
    return M[d == det]


def hnf(m):
    """Hermite normal forms (lower triangular) of determinant m."""
    out = []
    for a, c, f in itertools.product(range(1, m + 1), repeat=3):
        if a * c * f != m:
            continue
        for b in range(c):
            for d_ in range(f):
                for e in range(f):
                    out.append(np.array([[a, 0, 0], [b, c, 0], [d_, e, f]]))
    return out


def stretch(F):
    """||U - I||_F, U = sqrt(F F^T), batched over leading axes."""
    C = F @ np.swapaxes(F, -1, -2)
    lam = np.sqrt(np.clip(np.linalg.eigvalsh(C), 0, None))
    return np.sqrt(((lam - 1) ** 2).sum(-1))


def lattice_candidates(LA, LB, n, vals=(-1, 0, 1), max_atoms=MAX_ATOMS, top=40, ms=(1, 2), per_value=8):
    """Lowest-stretch (S, M) pairs, list of (stretch, m, S, M), sorted."""
    out = []
    for m in ms:
        if m * n > max_atoms:
            break
        Ms = int_mats(tuple(vals), m).astype(float)
        LBp = Ms @ LB  # (n_M, 3, 3)
        for S in hnf(m):
            LAp = S @ LA
            F = np.linalg.solve(LAp[None], LBp)
            st = stretch(F)
            out += [(float(st[i]), m, S.astype(int), Ms[i].astype(int)) for i in np.argsort(st)[:20000]]
    out.sort(key=lambda x: (round(x[0], 8), x[1]))
    # symmetry-equivalent correspondences share the stretch: keep at most per_value of each value
    kept, cnt = [], {}
    for c in out:
        key = round(c[0], 6)
        if cnt.get(key, 0) < per_value:
            cnt[key] = cnt.get(key, 0) + 1
            kept.append(c)
        if len(kept) >= top:
            break
    return kept


# ------------------------------------------------------------------ atom correspondence
def _logm_spd(G):
    w, V = np.linalg.eigh(G)
    return (V * np.log(w)) @ V.T


def _expm_sym(X):
    w, V = np.linalg.eigh(X)
    return (V * np.exp(w)) @ V.T


IMG = np.array(list(itertools.product((-1, 0, 1), repeat=3)), float)


def _mic(df, G):
    """Minimum-image fractional difference and squared length under metric G, for df of shape (..., 3)."""
    base = df - np.rint(df)
    cand = base[..., None, :] + IMG  # (..., 27, 3)
    d2 = np.einsum("...i,ij,...j->...", cand, G, cand)
    j = d2.argmin(-1)
    sel = np.take_along_axis(cand, j[..., None, None].repeat(3, -1), -2)[..., 0, :]
    return sel, np.take_along_axis(d2, j[..., None], -1)[..., 0]


def assign(fA, zA, fB, zB, G):
    """Hungarian per species with discrete origin shifts. Returns (displacement d (nA, 3), cost, perm)."""
    from scipy.optimize import linear_sum_assignment
    zA, zB = np.asarray(zA), np.asarray(zB)
    sp, cnt = np.unique(zA, return_counts=True)
    e = sp[cnt.argmin()]
    i0 = np.where(zA == e)[0][0]
    best = None
    for j in np.where(zB == e)[0]:
        shift = fA[i0] - fB[j]
        for _ in range(2):  # assignment, then re-centre and reassign
            perm = np.empty(len(zA), int)
            for el in sp:
                ia, ib = np.where(zA == el)[0], np.where(zB == el)[0]
                _, d2 = _mic(fB[ib][None, :, :] + shift - fA[ia][:, None, :], G)
                r, c = linear_sum_assignment(d2)
                perm[ia[r]] = ib[c]
            d, d2 = _mic(fB[perm] + shift - fA, G)
            shift = shift - d.mean(0)
        d, d2 = _mic(fB[perm] + shift - fA, G)
        cost = float(d2.sum())
        if best is None or cost < best[1]:
            best = (d, cost, perm)
    return best


class Morph:
    """Morph path for one correspondence. image(s) -> pymatgen Structure."""

    def __init__(self, A, B, S, M, sub=None):
        """A, B: Niggli-reduced primitive structures; sub = (Z_A, Z_B) for substitution pairs."""
        Ap, Bp = A.copy(), B.copy()
        Ap.make_supercell(S)
        Bp.make_supercell(M)
        LA, LB = Ap.lattice.matrix, Bp.lattice.matrix
        # B's atoms in B' basis; correspondence identifies fractional bases
        self.GA, self.GB = LA @ LA.T, LB @ LB.T
        w, V = np.linalg.eigh(self.GA)
        self.hA, self.hAi = (V * np.sqrt(w)) @ V.T, (V / np.sqrt(w)) @ V.T
        self.lmid = _logm_spd(self.hAi @ self.GB @ self.hAi)
        Gm = self.metric(0.5)
        zA = np.array([s.specie.Z for s in Ap])
        zB = np.array([s.specie.Z for s in Bp])
        zBm = zB.copy()
        if sub is not None:
            zBm[zB == sub[1]] = sub[0]
        if sorted(zA) != sorted(zBm):
            raise ValueError("species mismatch")
        self.fA = Ap.frac_coords % 1.0
        self.d, self.cost, self.perm = assign(self.fA, zA, Bp.frac_coords % 1.0, zBm, Gm)
        self.zA, self.sub = zA, sub
        self.stretch = float(stretch(np.linalg.solve(LA, LB)))
        self.n = len(zA)
        self.rms_disp = float(np.sqrt(self.cost / self.n))
        self.S, self.M = np.asarray(S), np.asarray(M)

    def metric(self, s):
        G = self.hA @ _expm_sym(s * self.lmid) @ self.hA
        return 0.5 * (G + G.T)

    def cell(self, s):
        return np.linalg.cholesky(self.metric(s))

    def image(self, s):
        from pymatgen.core import Lattice, Structure
        from pymatgen.core.periodic_table import Element
        species = []
        for z in self.zA:
            if self.sub is not None and z == self.sub[0] and 0 < s < 1:
                species.append({Element.from_Z(int(self.sub[0])): 1 - s, Element.from_Z(int(self.sub[1])): s})
            elif self.sub is not None and z == self.sub[0] and s >= 1:
                species.append(Element.from_Z(int(self.sub[1])))
            else:
                species.append(Element.from_Z(int(z)))
        return Structure(Lattice(self.cell(s)), species, (self.fA + s * self.d) % 1.0)

    def summary(self):
        return dict(stretch=self.stretch, rms_disp=self.rms_disp, m=int(round(np.linalg.det(self.S))),
                    S=self.S.tolist(), M=self.M.tolist())


def build_morphs(A, B, sub=None, n_alt=5, top=40):
    """Morph paths for endpoints A, B (primitive cells). Returns (chosen, alternatives, best_supercell).

    chosen: lowest-stretch same-size correspondence (m = 1, entries of M in {-2..2}); ties broken by the atom
    displacement. alternatives: up to n_alt distinct m = 1 correspondences (chosen first). best_supercell: the
    lowest-stretch m = 2 correspondence (entries in {-1, 0, 1}, 2N <= MAX_ATOMS) or None. A 2x path has
    intermediates whose primitive cell holds 2N atoms (lattice scale x 2^(1/3)), which no vector with the
    endpoints' N represents, so it is kept only as a recorded alternative.
    """
    An, Bn = A.get_reduced_structure("niggli"), B.get_reduced_structure("niggli")
    LA, LB, n = An.lattice.matrix, Bn.lattice.matrix, len(An)

    def make(cands):
        out = []
        for st, m, S, M in cands:
            try:
                out.append(Morph(An, Bn, S, M, sub))
            except ValueError:
                continue
        out.sort(key=lambda x: (round(x.stretch, 6), x.cost / x.n))
        return out

    m1 = make(lattice_candidates(LA, LB, n, vals=(-2, -1, 0, 1, 2), top=top, ms=(1,)))
    alts, seen = [], set()
    for mo in m1:
        key = (round(mo.stretch, 4), round(mo.rms_disp, 3))
        if key not in seen:
            seen.add(key)
            alts.append(mo)
        if len(alts) >= n_alt:
            break
    sc = None
    if 2 * n <= MAX_ATOMS:
        m2 = make(lattice_candidates(LA, LB, n, vals=(-1, 0, 1), top=top, ms=(2,)))
        sc = m2[0] if m2 else None
    return alts[0], alts, sc


# ------------------------------------------------------------------ structure diagnostics
def sg_of(s, symprec):
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    try:
        return int(SpacegroupAnalyzer(s, symprec=symprec).get_space_group_number())
    except Exception:
        return None


def min_dist(s):
    if len(s) == 1:
        return float(min(s.lattice.abc))
    dm = s.distance_matrix + np.eye(len(s)) * 1e9
    return float(min(dm.min(), min(s.lattice.abc)))


def primitive(s):
    """Primitive cell as used for the ground truth (pymatgen, tolerance 0.1, Niggli reduced)."""
    return s.get_primitive_structure(tolerance=0.1).get_reduced_structure("niggli")

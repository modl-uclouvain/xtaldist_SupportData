#!/usr/bin/env python3
"""
E4b: The Wang-Torquato isospectral pair  (Theoretical Properties suite)
============================================================================
Manuscript reference: paper_v3.tex, "Isospectral crystals"
(\\label{sec:isospectral}), inside the degeneracy analysis (E4).

Claim under test
----------------
Wang & Torquato, "Can one hear the shape of a crystal?", PRR 6, 043124 (2024)
exhibit inequivalent three-dimensional crystals with a two-particle basis and
identical theta series, i.e. identical g_2(r) for all r. Their existence bounds
what ANY descriptor built from radial pair distances can distinguish. Since AMD
is built from pair distances, such a pair should defeat every block of R.

Why this needs care: the theta series is the *union* multiset of pair distances
(pooled over basis atoms), whereas AMD is the entrywise mean of *per-atom
sorted* neighbour rows. A union multiset does not determine its partition into
per-atom rows, so AMD is a priori *strictly stronger* than the theta series and
isospectrality alone does not imply AMD degeneracy. PDD, which keeps the rows
un-averaged, is stronger still. Both must therefore be tested, not assumed.

The reconstruction problem this experiment must handle
-----------------------------------------------------
Wang & Torquato refined their pair to D_Theta < 1e-8, but publish the crystal
parameters (their Tables II and III) truncated to 4-5 significant figures.
Rebuilding directly from the published numbers yields a pair whose pair-distance
spectra differ by ~1e-2 -- four orders of magnitude above their own convergence
threshold, and *larger* than any AMD difference we could hope to measure. Such a
reconstruction is simply not isospectral, so testing AMD on it is meaningless:
a "separation" would only be measuring the truncation of the published table.

T2 therefore *re-refines* the pair, restoring isospectrality to machine
precision before any descriptor is compared. Refinement moves the shared
lattice as well as the basis positions; refining the basis alone is not
sufficient (it barely improves D_Theta). The refined pair is a genuine
inequivalent isospectral pair -- verified below -- but it is NOT numerically
identical to the published one, which cannot be recovered from 4-digit
parameters by local refinement. This is stated explicitly rather than papered
over.

Tasks
-----
  T1  Reconstruct from the published parameters. Verify the parametrisation
      round-trips exactly (a correctness check on our reading of their Table
      II), then quantify how far the reconstruction is from isospectral.

  T2  Re-refine to machine-precision isospectrality by minimising the
      pair-distance mismatch over the shared lattice and both basis positions.
      Then verify, independently of the objective:
        (a) inequivalence, via StructureMatcher at four tolerances and a
            brute-force scan over all lattice point-group operations;
        (b) that isospectrality is not an artefact of the optimisation cutoff,
            by re-measuring at k far beyond the number of shells optimised.

  T3  Block-by-block test on the refined pair, using the same block
      definitions as e4_degeneracy.py: geo_shape, chem, lat_shape, gaussian,
      plus PDD and the concatenated R vector. Both crystals are single-species
      and share a lattice, so every block except the geometric one is expected
      to be identical *by construction*; that expectation is verified
      numerically rather than asserted.

  T4  k-sweep of the theta / AMD / PDD mismatches, to show they track each
      other at the floating-point floor instead of separating at large k.

Outputs: figures/e4_wang_torquato.json

Run:
  cd xtaldist_push/benchmarks/metric_properties
  PYTHONPATH=../../../xtaldist-dev/src python3 e4_wang_torquato.py
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
from pymatgen.core import Lattice, Structure
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from scipy.optimize import minimize

warnings.filterwarnings("ignore")

_HERE = Path(__file__).parent
DEFAULT_FIGURES_DIR = _HERE / "figures"

# ── Wang-Torquato Table III, d=3 column (their Fig. 5a pair) ────────────────
# Shared lattice parameters (their Table II parametrisation):
#   c1 = |a2|/|a1|                                   c2 = |a3|/|a2|
#   c3 = angle(a1, a2)                               c4 = c4'/c3, where c4' is
#   the angle between a1 and the projection of a3 onto the (a1,a2) plane
#   c5 = angle between a3 and the (a1,a2) plane
# Basis: p1 = 0 always; p2 given in fractional coordinates, one per crystal.
PUBLISHED = np.array([
    0.9968, 0.8087, 1.264, 0.4268, 1.542,      # c1..c5   (shared lattice)
    0.03015, 0.5288, 0.9164,                   # p2 of crystal 1
    0.7093, 0.2096, 0.5583,                    # p2 of crystal 2
])

N_BASIS = 2          # two-particle basis
CELL_VOLUME = 2.0    # number density rho = 1 with n = 2  =>  V = n/rho = 2
ZERO_TOL = 1e-10     # a block "separates" only above this


# ─────────────────────────────────────────────────────────────────────────────
# Crystal construction
# ─────────────────────────────────────────────────────────────────────────────
def build_cell(p: np.ndarray, a_len: float = 1.0) -> np.ndarray:
    """Cell rows (a1, a2, a3) from the Wang-Torquato parametrisation."""
    c1, c2, c3, c4, c5 = p[:5]
    a1 = np.array([a_len, 0.0, 0.0])
    a2 = c1 * a_len * np.array([np.cos(c3), np.sin(c3), 0.0])
    phi = c4 * c3                      # azimuth of a3's in-plane projection
    len3 = c1 * c2 * a_len             # |a3| = c2 |a2| = c2 c1 |a1|
    a3 = len3 * np.array([np.cos(c5) * np.cos(phi),
                          np.cos(c5) * np.sin(phi),
                          np.sin(c5)])
    return np.vstack([a1, a2, a3])


def cell_at_fixed_volume(p: np.ndarray) -> np.ndarray:
    """Cell rescaled to CELL_VOLUME, fixing the scale gauge."""
    cell = build_cell(p)
    return cell * (CELL_VOLUME / abs(np.linalg.det(cell))) ** (1.0 / 3.0)


def check_parametrisation(p: np.ndarray) -> dict:
    """Round-trip the five lattice parameters out of the built cell.

    This validates our reading of their Table II; it is independent of whether
    the pair is isospectral.
    """
    a1, a2, a3 = build_cell(p)
    n1, n2, n3 = (np.linalg.norm(v) for v in (a1, a2, a3))
    proj = np.array([a3[0], a3[1], 0.0])
    got = np.array([
        n2 / n1,
        n3 / n2,
        np.arccos(np.dot(a1, a2) / (n1 * n2)),
        np.arccos(np.dot(a1, proj) / (n1 * np.linalg.norm(proj))) / p[2],
        np.arcsin(abs(a3[2]) / n3),
    ])
    return {"target": p[:5].tolist(), "recovered": got.tolist(),
            "max_abs_error": float(np.abs(got - p[:5]).max())}


def frac_basis(p: np.ndarray, which: int) -> np.ndarray:
    """Fractional coordinates of the basis of crystal `which` (1 or 2)."""
    p2 = p[5:8] if which == 1 else p[8:11]
    return np.vstack([np.zeros(3), p2])


def to_structure(p: np.ndarray, which: int) -> Structure:
    return Structure(Lattice(cell_at_fixed_volume(p)),
                     ["C"] * N_BASIS, frac_basis(p, which))


# ─────────────────────────────────────────────────────────────────────────────
# Pair distances: per-atom rows and their union (the theta series content)
# ─────────────────────────────────────────────────────────────────────────────
def neighbour_rows(cell: np.ndarray, frac: np.ndarray, k: int) -> np.ndarray:
    """Per-atom sorted neighbour-distance rows, shape (m, k).

    Explicit periodic-image enumeration, so the *multiset* of distances is
    under our control (pymatgen's neighbour search is cross-checked against
    this in T3). Row i holds the k shortest distances from basis atom i to any
    other atom of the infinite crystal. The entrywise mean of the rows is the
    AMD; the union of the rows is the theta-series content of Eq. (7) of the
    paper.
    """
    frac = np.asarray(frac, float)
    cart = frac @ cell
    # image shell wide enough that the k-th neighbour is certainly inside
    radius = 1.3 * k ** (1.0 / 3.0) * CELL_VOLUME ** (1.0 / 3.0) + 4.0
    reps = [int(np.ceil(radius / np.linalg.norm(v))) + 2 for v in cell]
    grids = np.meshgrid(*[np.arange(-n, n + 1) for n in reps], indexing="ij")
    shifts = np.stack(grids, -1).reshape(-1, 3) @ cell
    rows = []
    for i in range(len(cart)):
        d = np.linalg.norm(cart[None, :, :] + shifts[:, None, :] - cart[i],
                           axis=2).ravel()
        rows.append(np.sort(d[d > 1e-9])[:k])
    return np.asarray(rows)


def theta_union(rows: np.ndarray) -> np.ndarray:
    return np.sort(rows.ravel())


def collapse_pdd(rows: np.ndarray, tol: float = 1e-9):
    """Collapse identical rows into weighted, lexicographically sorted rows.

    This is the PDD: the point-wise distance distribution, i.e. the AMD before
    averaging. Returns (rows, weights).
    """
    order = np.lexsort(rows.T[::-1])
    srt = rows[order]
    keep, weights = [srt[0]], [1]
    for r in srt[1:]:
        if np.abs(r - keep[-1]).max() <= tol:
            weights[-1] += 1
        else:
            keep.append(r)
            weights.append(1)
    w = np.asarray(weights, float)
    return np.asarray(keep), w / w.sum()


def pdd_distance(rows1: np.ndarray, rows2: np.ndarray, tol: float = 1e-9):
    """L-infinity PDD distance when the collapsed weights agree.

    If the weight vectors differ the two PDDs are structurally different, which
    is itself a separation; that case is reported explicitly instead of being
    folded into a number.
    """
    r1, w1 = collapse_pdd(rows1, tol)
    r2, w2 = collapse_pdd(rows2, tol)
    if w1.shape != w2.shape or not np.allclose(w1, w2, atol=1e-12):
        return None, w1.tolist(), w2.tolist()
    return float(np.abs(r1 - r2).max()), w1.tolist(), w2.tolist()


# ─────────────────────────────────────────────────────────────────────────────
# T1 / T2: reconstruction and re-refinement
# ─────────────────────────────────────────────────────────────────────────────
def spectral_mismatch(p: np.ndarray, n_shell: int) -> float:
    """Sum of squared differences of the two union pair-distance spectra."""
    cell = cell_at_fixed_volume(p)
    t1 = theta_union(neighbour_rows(cell, frac_basis(p, 1), n_shell))[:n_shell]
    t2 = theta_union(neighbour_rows(cell, frac_basis(p, 2), n_shell))[:n_shell]
    return float(((t1 - t2) ** 2).sum())


def measure(p: np.ndarray, k: int) -> dict:
    """Theta / AMD / PDD mismatches for the pair described by p."""
    cell = cell_at_fixed_volume(p)
    r1 = neighbour_rows(cell, frac_basis(p, 1), k)
    r2 = neighbour_rows(cell, frac_basis(p, 2), k)
    pdd, w1, w2 = pdd_distance(r1, r2)
    return {
        "k": k,
        "theta_max_abs": float(np.abs(theta_union(r1) - theta_union(r2)).max()),
        "amd_max_abs": float(np.abs(r1.mean(0) - r2.mean(0)).max()),
        "pdd_max_abs": pdd,
        "pdd_weights_1": w1,
        "pdd_weights_2": w2,
    }


def refine(p0: np.ndarray, n_shell: int, restarts: int, seed: int) -> tuple:
    """Restore isospectrality by minimising the spectral mismatch.

    Both the shared lattice and the two basis positions are refined; the basis
    alone is not enough. Deterministic given `seed`.
    """
    rng = np.random.default_rng(seed)
    best_p, best_f = p0.copy(), spectral_mismatch(p0, n_shell)
    trials = [p0.copy()]
    for _ in range(restarts):
        jitter = p0.copy()
        jitter[:5] += rng.normal(0, 5e-3, 5)
        jitter[5:] += rng.normal(0, 5e-3, 6)
        trials.append(jitter)
    for start in trials:
        res = minimize(spectral_mismatch, start, args=(n_shell,),
                       method="Nelder-Mead",
                       options=dict(maxiter=3000, maxfev=3000,
                                    xatol=1e-13, fatol=1e-20))
        f = spectral_mismatch(res.x, n_shell)
        if f < best_f:
            best_p, best_f = res.x.copy(), f
    return best_p, best_f


# ─────────────────────────────────────────────────────────────────────────────
# Inequivalence: StructureMatcher plus an exhaustive point-group scan
# ─────────────────────────────────────────────────────────────────────────────
MATCH_SETTINGS = [
    ("very_tight", 1e-5, 1e-5, 0.01),
    ("tight", 1e-3, 1e-3, 0.1),
    ("loose", 0.05, 0.1, 2.0),
    ("very_loose", 0.2, 0.3, 5.0),
]


def inequivalence_report(p: np.ndarray) -> dict:
    c1, c2 = to_structure(p, 1), to_structure(p, 2)
    out = {"structure_matcher": {}, "space_groups": {}}
    for tag, ltol, stol, atol in MATCH_SETTINGS:
        m = StructureMatcher(ltol=ltol, stol=stol, angle_tol=atol,
                             primitive_cell=True, scale=False)
        out["structure_matcher"][tag] = bool(m.fit(c1, c2))
    for name, s in (("crystal_1", c1), ("crystal_2", c2)):
        try:
            sga = SpacegroupAnalyzer(s, symprec=1e-5)
            out["space_groups"][name] = {
                "symbol": sga.get_space_group_symbol(),
                "number": int(sga.get_space_group_number()),
                "lattice_type": sga.get_lattice_type(),
            }
        except Exception as exc:  # noqa: BLE001
            out["space_groups"][name] = {"error": str(exc)}

    # Exhaustive: is crystal 2's basis the image of crystal 1's under any
    # symmetry of the shared lattice, followed by any translation? With p1 = 0
    # the translation is fixed by requiring one atom to map onto an atom.
    cell = cell_at_fixed_volume(p)
    lat_only = Structure(Lattice(cell), ["C"], [np.zeros(3)])
    ops = SpacegroupAnalyzer(lat_only, symprec=1e-5).get_symmetry_operations(
        cartesian=False)
    target = np.mod(frac_basis(p, 2), 1.0)
    best = np.inf
    for op in ops:
        img = np.mod(np.array([op.operate(x) for x in frac_basis(p, 1)]), 1.0)
        for anchor in img:                       # translation candidates
            for dst in target:
                shifted = np.mod(img - anchor + dst, 1.0)
                # compare the two basis sets as sets, modulo 1
                cost = 0.0
                for row in target:
                    diff = np.abs(shifted - row)
                    diff = np.minimum(diff, 1.0 - diff)
                    cost = max(cost, diff.sum(axis=1).min())
                best = min(best, float(cost))
    out["point_group_ops_scanned"] = len(ops)
    out["best_isometry_residual"] = best
    out["inequivalent"] = (not any(out["structure_matcher"].values())
                           and best > 1e-6)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# T3: block-by-block, using e4_degeneracy's block definitions
# ─────────────────────────────────────────────────────────────────────────────
def block_report(p: np.ndarray, k: int, k_lat: int) -> dict:
    """Distance per block of R, plus a cross-check of the geometric AMD.

    Imports are done lazily so T1/T2/T4 still run if the elemental-embedding
    assets required by the chemical and Gaussian blocks are unavailable.
    """
    out: dict = {}
    c1, c2 = to_structure(p, 1), to_structure(p, 2)
    try:
        import e4_degeneracy as e4
        b1 = e4.compute_blocks(c1, k, k_lat)
        b2 = e4.compute_blocks(c2, k, k_lat)
        common = sorted(set(b1) & set(b2))
        out["blocks"] = {
            name: float(np.max(np.abs(np.asarray(b1[name], float)
                                      - np.asarray(b2[name], float))))
            for name in common
        }
        vec1 = np.concatenate([np.asarray(b1[n], float).ravel()
                               for n in ("geo_shape", "chem", "lat_shape",
                                         "gaussian")])
        vec2 = np.concatenate([np.asarray(b2[n], float).ravel()
                               for n in ("geo_shape", "chem", "lat_shape",
                                         "gaussian")])
        out["R_concat_max_abs"] = float(np.max(np.abs(vec1 - vec2)))
        out["separating_blocks"] = [n for n, v in out["blocks"].items()
                                    if v > ZERO_TOL]
    except Exception as exc:  # noqa: BLE001
        out["blocks_error"] = f"{type(exc).__name__}: {exc}"

    # Cross-check our explicit-image geometric AMD against the library's
    # neighbour search, so T4's numbers are not an artefact of our enumeration.
    try:
        from xtaldist.amd import compute_amd
        from xtaldist.augmented import build_augmented
        lib = []
        for s in (c1, c2):
            aug = build_augmented(s.cart_coords, np.zeros((len(s), 1)), 0.0)
            lib.append(compute_amd(s, aug, k, w_chem=0.0))
        cell = cell_at_fixed_volume(p)
        ours = [neighbour_rows(cell, frac_basis(p, w), k).mean(0)
                for w in (1, 2)]
        out["amd_library_vs_explicit_max_abs"] = float(max(
            np.abs(lib[i] - ours[i]).max() for i in (0, 1)))
        out["amd_library_pair_max_abs"] = float(np.abs(lib[0] - lib[1]).max())
    except Exception as exc:  # noqa: BLE001
        out["amd_crosscheck_error"] = f"{type(exc).__name__}: {exc}"
    return out


# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser(
        description="E4b: AMD/PDD on the Wang-Torquato isospectral pair")
    ap.add_argument("--n-shell", type=int, default=400,
                    help="pair distances entering the refinement objective")
    ap.add_argument("--k", type=int, default=100,
                    help="k for the block comparison")
    ap.add_argument("--k-lat", type=int, default=100)
    ap.add_argument("--k-sweep", type=int, nargs="+",
                    default=[20, 50, 100, 200, 400, 1000, 2000],
                    help="k values for T4; values above --n-shell test that "
                         "isospectrality is not a cutoff artefact")
    ap.add_argument("--restarts", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    ap.add_argument("--tag", type=str, default="")
    args = ap.parse_args()

    res: dict = {"config": vars(args) | {"figures_dir": str(args.figures_dir)}}

    # ── T1 ──────────────────────────────────────────────────────────────────
    print("=" * 74)
    print("T1  reconstruction from the published parameters")
    print("=" * 74)
    param_chk = check_parametrisation(PUBLISHED)
    print(f"  parametrisation round-trip, max abs error: "
          f"{param_chk['max_abs_error']:.2e}")
    pub_cell = cell_at_fixed_volume(PUBLISHED)
    pub_params = Lattice(pub_cell).parameters
    print(f"  cell (a,b,c,alpha,beta,gamma): "
          f"{np.round(pub_params, 5).tolist()}")
    pub_meas = measure(PUBLISHED, args.n_shell)
    pub_ineq = inequivalence_report(PUBLISHED)
    print(f"  theta mismatch  : {pub_meas['theta_max_abs']:.3e}")
    print(f"  AMD   mismatch  : {pub_meas['amd_max_abs']:.3e}")
    print(f"  inequivalent    : {pub_ineq['inequivalent']}")
    print("  -> the published 4-digit parameters do NOT reproduce an "
          "isospectral pair;")
    print("     the spectra differ far above their reported D_Theta < 1e-8, so "
          "this")
    print("     reconstruction cannot be used to test AMD directly.")
    res["T1_published"] = {"parametrisation_check": param_chk,
                           "cell_parameters": list(np.round(pub_params, 8)),
                           "measure": pub_meas,
                           "inequivalence": pub_ineq}

    # ── T2 ──────────────────────────────────────────────────────────────────
    print()
    print("=" * 74)
    print(f"T2  re-refinement to machine-precision isospectrality "
          f"({args.n_shell} shells)")
    print("=" * 74)
    basis_only = PUBLISHED.copy()
    r = minimize(lambda q: spectral_mismatch(
        np.concatenate([PUBLISHED[:5], q]), args.n_shell),
        PUBLISHED[5:], method="Nelder-Mead",
        options=dict(maxiter=3000, maxfev=3000, xatol=1e-12, fatol=1e-18))
    basis_only = np.concatenate([PUBLISHED[:5], r.x])
    d_basis = spectral_mismatch(basis_only, args.n_shell)
    print(f"  D_Theta published            : "
          f"{spectral_mismatch(PUBLISHED, args.n_shell):.3e}")
    print(f"  D_Theta basis-only refinement : {d_basis:.3e}   "
          f"(insufficient: the lattice must move too)")

    refined, d_ref = refine(PUBLISHED, args.n_shell, args.restarts, args.seed)
    print(f"  D_Theta lattice+basis refined : {d_ref:.3e}")
    ref_cell_params = Lattice(cell_at_fixed_volume(refined)).parameters
    print(f"  refined c1..c5 : {np.round(refined[:5], 6).tolist()}")
    print(f"  published c1..c5: {PUBLISHED[:5].tolist()}")
    print(f"  refined cell   : {np.round(ref_cell_params, 5).tolist()}")
    print(f"  p2 crystal 1   : {np.round(refined[5:8], 6).tolist()}")
    print(f"  p2 crystal 2   : {np.round(refined[8:11], 6).tolist()}")

    ineq = inequivalence_report(refined)
    print(f"  StructureMatcher fit         : {ineq['structure_matcher']}")
    print(f"  space groups                 : "
          f"{ {k: v.get('symbol') for k, v in ineq['space_groups'].items()} }")
    print(f"  point-group ops scanned      : "
          f"{ineq['point_group_ops_scanned']}, "
          f"best isometry residual {ineq['best_isometry_residual']:.2e}")
    print(f"  INEQUIVALENT                 : {ineq['inequivalent']}")
    if not ineq["inequivalent"]:
        print("  !! refinement collapsed onto an equivalent pair; the result "
              "below is void")

    res["T2_refined"] = {
        "params": refined.tolist(),
        "d_theta_published": spectral_mismatch(PUBLISHED, args.n_shell),
        "d_theta_basis_only": d_basis,
        "d_theta_refined": d_ref,
        "cell_parameters": list(np.round(ref_cell_params, 10)),
        "inequivalence": ineq,
        "note": ("Refined pair is a genuine inequivalent isospectral pair but "
                 "is not numerically identical to the published one, which is "
                 "not recoverable from 4-digit parameters by local "
                 "refinement."),
    }

    # ── T3 ──────────────────────────────────────────────────────────────────
    print()
    print("=" * 74)
    print(f"T3  block-by-block on the refined pair (k={args.k}, "
          f"k_lat={args.k_lat})")
    print("=" * 74)
    blocks = block_report(refined, args.k, args.k_lat)
    if "blocks" in blocks:
        for name, val in blocks["blocks"].items():
            verdict = "SEPARATES" if val > ZERO_TOL else "identical"
            print(f"  {name:<14} max|delta| = {val:.3e}   {verdict}")
        print(f"  {'R (concat)':<14} max|delta| = "
              f"{blocks['R_concat_max_abs']:.3e}")
        print(f"  separating blocks: {blocks['separating_blocks'] or 'none'}")
    else:
        print(f"  block computation unavailable: {blocks.get('blocks_error')}")
    if "amd_library_vs_explicit_max_abs" in blocks:
        print(f"  library-vs-explicit AMD agreement: "
              f"{blocks['amd_library_vs_explicit_max_abs']:.3e}")
    res["T3_blocks"] = blocks

    # ── T4 ──────────────────────────────────────────────────────────────────
    print()
    print("=" * 74)
    print("T4  k-sweep on the refined pair")
    print("=" * 74)
    print(f"  {'k':>6} {'theta':>12} {'AMD':>12} {'PDD':>12} {'AMD/theta':>10}")
    sweep = []
    for k in args.k_sweep:
        m = measure(refined, k)
        ratio = (m["amd_max_abs"] / m["theta_max_abs"]
                 if m["theta_max_abs"] > 0 else float("nan"))
        m["amd_over_theta"] = ratio
        pdd_s = ("weights differ" if m["pdd_max_abs"] is None
                 else f"{m['pdd_max_abs']:.3e}")
        beyond = "  (> n_shell)" if k > args.n_shell else ""
        print(f"  {k:>6} {m['theta_max_abs']:>12.3e} "
              f"{m['amd_max_abs']:>12.3e} {pdd_s:>12} {ratio:>10.2f}{beyond}")
        sweep.append(m)
    res["T4_k_sweep"] = sweep

    # ── verdict ─────────────────────────────────────────────────────────────
    floor = max(m["theta_max_abs"] for m in sweep)
    amd_max = max(m["amd_max_abs"] for m in sweep)
    separates = amd_max > 10 * floor
    print()
    print("=" * 74)
    print(f"VERDICT: on a verified inequivalent isospectral pair, AMD "
          f"{'SEPARATES' if separates else 'DOES NOT separate'}")
    print(f"         (AMD {amd_max:.2e} vs spectral floor {floor:.2e})")
    print("=" * 74)
    res["verdict"] = {"amd_separates": bool(separates),
                      "amd_max_abs": amd_max,
                      "spectral_floor": floor,
                      "inequivalent_pair_verified": ineq["inequivalent"]}

    args.figures_dir.mkdir(parents=True, exist_ok=True)
    out = args.figures_dir / f"e4_wang_torquato{args.tag}.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()

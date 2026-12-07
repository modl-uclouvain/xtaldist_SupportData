#!/usr/bin/env python3
"""
E4d: Exact degeneracies -- chirality and averaging loss  (Theoretical Properties)
============================================================================
Manuscript reference: paper_v3.tex, degeneracy analysis (E4), the "Chirality"
and "Averaging loss" rows of the degeneracy resolution matrix.

Two minimal demonstrations, each on a single pair. Both are EXACT: the expected
block differences are 0.0 in exact arithmetic, not a numerical floor. No dataset
and no optimisation are needed, so the script runs in seconds.

  T1  Chirality.       One chiral crystal (alpha-quartz, P3_1 21) versus its
                       enantiomorph. No block of R separates them, and neither
                       does the PDD.

  T2  Averaging loss.  One pair with identical AMD but different PDD. The
                       geometric AMD does not separate them; the PDD does.

--------------------------------------------------------------------------
T1: why the improper operation must be an inversion
--------------------------------------------------------------------------
The obvious recipe -- negate one fractional coordinate, f_x -> -f_x -- is NOT
an isometry unless the cell is orthogonal. In a general cell it is a shear
composed with a reflection and it changes distances: on a hexagonal test cell
it perturbs the geometric block by 7e-2, which would be misread as the
descriptor "separating" the pair.

The correct improper isometry is inversion of ALL fractional coordinates,

    f -> -f      (determinant -1 in 3D, hence improper).

Distances depend on difference vectors through the Gram matrix G,
d(i,j)^2 = (f_i - f_j)^T G (f_i - f_j), and inversion sends every difference
vector to its negative, leaving the quadratic form unchanged. Every pair
distance is therefore preserved exactly, so every block is degenerate. For a
chiral crystal the image is the enantiomorph, a genuinely different crystal.

Ground truth for chirality is the space group, NOT StructureMatcher. A crystal
is chiral exactly when no improper operation maps it onto itself, i.e. when its
space group is one of the 65 Sohncke groups. StructureMatcher matches up to ANY
isometry, improper ones included, so it reports a chiral crystal and its
enantiomorph as the SAME crystal. That blindness is measured and reported here
rather than relied upon.

--------------------------------------------------------------------------
T2: an exact AMD-degenerate, PDD-distinct pair
--------------------------------------------------------------------------
AMD is the entrywise mean of the sorted per-site neighbour rows; the PDD keeps
the rows. Averaging is not injective, so distinct crystals can share an AMD.

Searching continuously for such a pair is over-constrained (matching k AMD
entries with a handful of structural parameters does not converge). Instead the
pair is built exactly in one dimension, where all distances are integers:

    S1 = {0, 1, 4, 7}  (mod 16)        S2 = {0, 2, 5, 7}  (mod 16)

These two 4-point periodic sets have IDENTICAL AMD at every k (verified by
exhaustive integer search over subsets of Z_16, up to translation and
reflection) but different PDDs: S1 has four distinct rows, S2 has two. The row
weights therefore differ, 4x(1/4) versus 2x(1/2), so the PDDs are structurally
different and not merely numerically close.

Each set is embedded as a chain along z in a tetragonal cell
diag(L, L, P). L is chosen large enough that the first k neighbours of every
site are intrachain, so the 3D descriptors reduce to the exact 1D construction.
The needed L grows with k and is derived in `lateral_spacing`; the script
verifies the reduction held instead of assuming it.

This is a synthetic periodic point set, not a physical crystal. It is a
statement about the descriptor, not about materials.

Outputs: figures/e4_exact_degeneracies.json

Run:
  cd xtaldist-dev/benchmarks/metric_properties
  PYTHONPATH=../../src python3 e4_exact_degeneracies.py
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

from e4_degeneracy import SIGMA_BANKS, compute_blocks

warnings.filterwarnings("ignore")

_HERE = Path(__file__).parent
DEFAULT_FIGURES_DIR = _HERE / "figures"

# a block "separates" a pair only above this
RESOLVE_TOL = 1e-12

# ── T1: alpha-quartz, SiO2, P3_1 21 (space group 152, Sohncke) ──────────────
QUARTZ_CELL = (4.9137, 4.9137, 5.4047, 90.0, 90.0, 120.0)
QUARTZ_U = 0.4697                       # Si Wyckoff 3a
QUARTZ_O = (0.4135, 0.2669, 0.1191)     # O  Wyckoff 6c

# The 65 Sohncke (chiral) space groups: those containing only proper operations.
SOHNCKE = {
    1, 3, 4, 5, 16, 17, 18, 19, 20, 21, 22, 23, 24,
    75, 76, 77, 78, 79, 80, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98,
    143, 144, 145, 146, 149, 150, 151, 152, 153, 154, 155,
    168, 169, 170, 171, 172, 173, 177, 178, 179, 180, 181, 182,
    195, 196, 197, 198, 199, 207, 208, 209, 210, 211, 212, 213, 214,
}

# Enantiomorphic space-group partners. Inversion must map a structure's group
# onto itself or onto its partner; an independent control on the operation.
ENANTIOMORPH_PARTNER = {
    76: 78, 78: 76, 91: 95, 95: 91, 92: 96, 96: 92,
    144: 145, 145: 144, 151: 153, 153: 151, 152: 154, 154: 152,
    169: 170, 170: 169, 171: 172, 172: 171, 178: 179, 179: 178,
    180: 181, 181: 180, 212: 213, 213: 212,
}

# ── T2: the exact 1D AMD-degenerate, PDD-distinct pair ─────────────────────
AVG_PERIOD = 16
AVG_SET_1 = (0, 1, 4, 7)
AVG_SET_2 = (0, 2, 5, 7)


# ─────────────────────────────────────────────────────────────────────────────
# Shared helpers
# ─────────────────────────────────────────────────────────────────────────────
def neighbour_rows(s: Structure, k: int, lateral_reps: int = 1) -> np.ndarray:
    """Per-site sorted neighbour-distance rows, shape (n_sites, k).

    Explicit periodic-image enumeration, so the distance multiset is under our
    control. Used for the PDD and as an independent cross-check of the
    library's geometric AMD.
    """
    cell = np.asarray(s.lattice.matrix, float)
    cart = np.asarray(s.cart_coords, float)
    n = len(cart)
    reps = []
    for v in cell:
        # enough images along each axis to cover k neighbours
        reps.append(max(lateral_reps, int(np.ceil(k / max(n, 1))) + 3)
                    if np.linalg.norm(v) < 1e3 else lateral_reps)
    grids = np.meshgrid(*[np.arange(-r, r + 1) for r in reps], indexing="ij")
    shifts = np.stack(grids, -1).reshape(-1, 3) @ cell
    rows = []
    for i in range(n):
        d = np.linalg.norm(cart[None, :, :] + shifts[:, None, :] - cart[i],
                           axis=2).ravel()
        d = np.sort(d[d > 1e-9])
        if d.size < k:
            raise RuntimeError("image shell too small for requested k")
        rows.append(d[:k])
    return np.asarray(rows)


def collapse_pdd(rows: np.ndarray, tol: float = 1e-9):
    """Collapse duplicate rows into weighted, lexicographically sorted rows."""
    srt = rows[np.lexsort(rows.T[::-1])]
    keep, w = [srt[0]], [1]
    for r in srt[1:]:
        if np.abs(r - keep[-1]).max() <= tol:
            w[-1] += 1
        else:
            keep.append(r)
            w.append(1)
    wa = np.asarray(w, float)
    return np.asarray(keep), wa / wa.sum()


def pdd_report(r1: np.ndarray, r2: np.ndarray) -> dict:
    """PDD comparison of two equal-shape row matrices.

    Reports the L-inf distance between the lexicographically sorted row
    matrices, and separately whether the collapsed row weights agree. Differing
    weights mean the PDDs are structurally different, which is a stronger
    statement than a numerical gap.
    """
    l1 = r1[np.lexsort(r1.T[::-1])]
    l2 = r2[np.lexsort(r2.T[::-1])]
    a, wa = collapse_pdd(r1)
    b, wb = collapse_pdd(r2)
    return {
        "pdd_linf_sorted_rows": float(np.abs(l1 - l2).max()),
        "n_distinct_rows": [int(len(wa)), int(len(wb))],
        "row_weights": [wa.tolist(), wb.tolist()],
        "weights_equal": bool(wa.shape == wb.shape
                              and np.allclose(wa, wb, atol=1e-12)),
    }


def block_report(s1: Structure, s2: Structure, k: int, k_lat: int) -> dict:
    """Max absolute difference per block of R, using e4_degeneracy's blocks.

    The lattice block needs the k_lat shortest lattice vectors. For a cell with
    an extreme aspect ratio -- as in the chain embedding of T2, where the
    lateral length must dwarf the period -- that search does not converge at
    large k_lat. Rather than dropping the block, k_lat is reduced until the
    search succeeds and the value actually used is recorded.
    """
    used, b1, b2 = None, None, None
    trial = k_lat
    while trial >= 4:
        try:
            b1 = compute_blocks(s1, k, trial)
            b2 = compute_blocks(s2, k, trial)
            used = trial
            break
        except RuntimeError:
            trial //= 2
    if b1 is None:
        raise RuntimeError("block computation failed at every k_lat tried")
    names = ["geo_shape", "chem", "lat_shape"] + \
            [f"gauss_{n}" for n in SIGMA_BANKS] + ["gaussian"]
    d = {n: float(np.max(np.abs(np.asarray(b1[n], float)
                                - np.asarray(b2[n], float))))
         for n in names if n in b1 and n in b2}
    return {"blocks": d, "max_any_block": max(d.values()),
            "k_lat_used": used,
            "separating_blocks": [n for n, v in d.items() if v > RESOLVE_TOL]}


def matcher_says_same(s1: Structure, s2: Structure) -> bool | None:
    try:
        sm = StructureMatcher(ltol=1e-4, stol=1e-4, angle_tol=0.05,
                              primitive_cell=True, scale=False)
        return bool(sm.fit(s1, s2))
    except Exception:  # noqa: BLE001
        return None


# ─────────────────────────────────────────────────────────────────────────────
# T1: chirality
# ─────────────────────────────────────────────────────────────────────────────
def alpha_quartz() -> Structure:
    """alpha-quartz SiO2 in P3_1 21, generated from its Wyckoff positions."""
    lat = Lattice.from_parameters(*QUARTZ_CELL)
    u = QUARTZ_U
    x, y, z = QUARTZ_O
    si = [[u, 0.0, 1 / 3], [0.0, u, 2 / 3], [-u, -u, 0.0]]
    o = [[x, y, z], [-y, x - y, z + 1 / 3], [y - x, -x, z + 2 / 3],
         [y, x, -z], [x - y, -y, 2 / 3 - z], [-x, y - x, 1 / 3 - z]]
    return Structure(lat, ["Si"] * 3 + ["O"] * 6, si + o)


def enantiomorph(s: Structure) -> Structure:
    """Mirror image, built as inversion of all fractional coordinates.

    Improper in 3D and preserves the Gram matrix, hence every distance. A
    coordinate-wise flip is deliberately NOT used: in a non-orthogonal cell it
    is not an isometry.
    """
    return Structure(s.lattice, [sp.symbol for sp in s.species],
                     -np.asarray(s.frac_coords, float))


def gram_isometry_residual(s: Structure, m: Structure) -> float:
    """Distance-multiset deviation, computed in Gram arithmetic.

    An independent check that the operation really was an isometry, done
    without going through the descriptor code.
    """
    a = np.asarray(s.lattice.matrix, float)
    g = a @ a.T

    def spectrum(x):
        f = np.asarray(x.frac_coords, float)
        d = f[:, None, :] - f[None, :, :]
        q = np.einsum("ijk,kl,ijl->ij", d, g, d)
        return np.sort(np.sqrt(np.maximum(q, 0.0)).ravel())

    return float(np.max(np.abs(spectrum(s) - spectrum(m))))


def task_chirality(k: int, k_lat: int, symprec: float) -> dict:
    s = alpha_quartz()
    m = enantiomorph(s)

    sga = SpacegroupAnalyzer(s, symprec=symprec)
    num = int(sga.get_space_group_number())
    sym = sga.get_space_group_symbol()
    num_img = int(SpacegroupAnalyzer(m, symprec=symprec)
                  .get_space_group_number())
    expected = ENANTIOMORPH_PARTNER.get(num, num)

    out = {
        "structure": "alpha-quartz SiO2",
        "formula": s.composition.reduced_formula,
        "n_sites": len(s),
        "spacegroup": sym,
        "sg_number": num,
        "sg_number_image": num_img,
        "is_sohncke_hence_chiral": num in SOHNCKE,
        "partner_control_ok": num_img in (num, expected),
        "gram_isometry_residual": gram_isometry_residual(s, m),
        # measured, not assumed: StructureMatcher is chirality-blind
        "matcher_says_same_crystal": matcher_says_same(s, m),
    }
    out.update(block_report(s, m, k, k_lat))
    r1, r2 = neighbour_rows(s, k), neighbour_rows(m, k)
    out["pdd"] = pdd_report(r1, r2)
    out["amd_explicit_max_abs"] = float(np.abs(r1.mean(0) - r2.mean(0)).max())
    out["degenerate"] = (out["max_any_block"] <= RESOLVE_TOL
                         and out["pdd"]["pdd_linf_sorted_rows"] <= RESOLVE_TOL)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# T2: averaging loss
# ─────────────────────────────────────────────────────────────────────────────
def lateral_spacing(k: int, n: int = 4, period: int = AVG_PERIOD) -> float:
    """Lateral cell length making the first k neighbours of every site intrachain.

    Along the chain there are n sites per period, so reaching k neighbours needs
    about k/n periods, i.e. a distance of about k*period/n. A factor of 2.5
    keeps the lateral images strictly outside that shell; the reduction is
    verified afterwards rather than trusted.
    """
    return 2.5 * k * period / n + 4.0 * period


def chain(points, period: int, lateral: float) -> Structure:
    """A 1D periodic point set embedded as a chain along z, single species."""
    lat = Lattice(np.diag([lateral, lateral, float(period)]))
    frac = [[0.0, 0.0, p / period] for p in points]
    return Structure(lat, ["C"] * len(points), frac)


def canonical_1d(points, period: int) -> tuple:
    """Canonical form of a 1D point set under translation and reflection.

    Used to certify that the two sets are genuinely different point sets and
    not the same one shifted or mirrored.
    """
    best = None
    for sgn in (1, -1):
        base = sorted((sgn * p) % period for p in points)
        for t in range(period):
            c = tuple(sorted((p + t) % period for p in base))
            c = tuple(sorted((p - min(c)) % period for p in c))
            if best is None or c < best:
                best = c
    return best


def task_averaging_loss(k: int, k_lat: int) -> dict:
    lateral = lateral_spacing(k, n=len(AVG_SET_1))
    s1 = chain(AVG_SET_1, AVG_PERIOD, lateral)
    s2 = chain(AVG_SET_2, AVG_PERIOD, lateral)

    r1 = neighbour_rows(s1, k, lateral_reps=1)
    r2 = neighbour_rows(s2, k, lateral_reps=1)

    # verify the 3D embedding really reduced to the 1D construction: the k-th
    # neighbour must be closer than the lateral spacing
    max_used = float(max(r1[:, -1].max(), r2[:, -1].max()))

    out = {
        "set_1": list(AVG_SET_1),
        "set_2": list(AVG_SET_2),
        "period": AVG_PERIOD,
        "lateral_spacing": lateral,
        "max_neighbour_distance_used": max_used,
        "reduction_to_1d_valid": bool(max_used < lateral),
        "distinct_point_sets": bool(
            canonical_1d(AVG_SET_1, AVG_PERIOD)
            != canonical_1d(AVG_SET_2, AVG_PERIOD)),
        "matcher_says_same_crystal": matcher_says_same(s1, s2),
        "amd_explicit_max_abs": float(np.abs(r1.mean(0) - r2.mean(0)).max()),
    }
    out.update(block_report(s1, s2, k, k_lat))
    out["pdd"] = pdd_report(r1, r2)
    out["amd_degenerate"] = out["amd_explicit_max_abs"] <= RESOLVE_TOL
    out["pdd_separates"] = (
        out["pdd"]["pdd_linf_sorted_rows"] > RESOLVE_TOL
        or not out["pdd"]["weights_equal"])
    return out


def task_averaging_loss_ksweep(ks, k_lat: int) -> list[dict]:
    sweep = []
    for k in ks:
        lateral = lateral_spacing(k, n=len(AVG_SET_1))
        s1 = chain(AVG_SET_1, AVG_PERIOD, lateral)
        s2 = chain(AVG_SET_2, AVG_PERIOD, lateral)
        r1 = neighbour_rows(s1, k, lateral_reps=1)
        r2 = neighbour_rows(s2, k, lateral_reps=1)
        p = pdd_report(r1, r2)
        sweep.append({
            "k": k,
            "amd_max_abs": float(np.abs(r1.mean(0) - r2.mean(0)).max()),
            "pdd_linf": p["pdd_linf_sorted_rows"],
            "n_distinct_rows": p["n_distinct_rows"],
            "reduction_to_1d_valid": bool(
                max(r1[:, -1].max(), r2[:, -1].max()) < lateral),
        })
    return sweep


# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser(
        description="E4d: exact chirality and averaging-loss degeneracies")
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--k-lat", type=int, default=100)
    ap.add_argument("--symprec", type=float, default=1e-3)
    ap.add_argument("--k-sweep", type=int, nargs="+",
                    default=[20, 50, 100, 200])
    ap.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    ap.add_argument("--tag", type=str, default="")
    args = ap.parse_args()

    res = {"experiment": "E4d_exact_degeneracies",
           "config": {k: (str(v) if isinstance(v, Path) else v)
                      for k, v in vars(args).items()},
           "resolve_tol": RESOLVE_TOL}

    # ── T1 ──────────────────────────────────────────────────────────────────
    print("=" * 74)
    print(f"T1  chirality  (k={args.k}, k_lat={args.k_lat})")
    print("=" * 74)
    t1 = task_chirality(args.k, args.k_lat, args.symprec)
    print(f"  structure                   : {t1['structure']} "
          f"({t1['formula']}, {t1['n_sites']} sites)")
    print(f"  space group                 : {t1['spacegroup']} "
          f"#{t1['sg_number']}  ->  image #{t1['sg_number_image']}")
    print(f"  Sohncke group, hence chiral  : "
          f"{t1['is_sohncke_hence_chiral']}")
    print(f"  enantiomorph-partner control : {t1['partner_control_ok']}")
    print(f"  Gram isometry residual       : "
          f"{t1['gram_isometry_residual']:.3e}")
    print(f"  StructureMatcher calls them the same crystal : "
          f"{t1['matcher_says_same_crystal']}  (it is chirality-blind)")
    for name, val in t1["blocks"].items():
        print(f"    {name:<12} max|delta| = {val:.3e}")
    print(f"    {'PDD':<12} max|delta| = "
          f"{t1['pdd']['pdd_linf_sorted_rows']:.3e}   "
          f"rows {t1['pdd']['n_distinct_rows']}")
    print(f"  no block separates the enantiomorph pair: {t1['degenerate']}")
    res["T1_chirality"] = t1

    # ── T2 ──────────────────────────────────────────────────────────────────
    print()
    print("=" * 74)
    print(f"T2  averaging loss  (k={args.k}, k_lat={args.k_lat})")
    print("=" * 74)
    t2 = task_averaging_loss(args.k, args.k_lat)
    print(f"  point sets (mod {t2['period']})      : "
          f"{t2['set_1']}  vs  {t2['set_2']}")
    print(f"  genuinely different point sets: {t2['distinct_point_sets']}")
    print(f"  lateral spacing              : {t2['lateral_spacing']:.1f} "
          f"(max neighbour used "
          f"{t2['max_neighbour_distance_used']:.1f})")
    print(f"  reduction to 1D valid        : {t2['reduction_to_1d_valid']}")
    print(f"  StructureMatcher calls them the same crystal : "
          f"{t2['matcher_says_same_crystal']}")
    print(f"  AMD  max|delta|              : "
          f"{t2['amd_explicit_max_abs']:.3e}")
    for name, val in t2["blocks"].items():
        print(f"    {name:<12} max|delta| = {val:.3e}")
    print(f"    {'PDD':<12} max|delta| = "
          f"{t2['pdd']['pdd_linf_sorted_rows']:.4f}")
    print(f"  distinct PDD rows            : "
          f"{t2['pdd']['n_distinct_rows']}  "
          f"weights equal = {t2['pdd']['weights_equal']}")
    print(f"  AMD degenerate               : {t2['amd_degenerate']}")
    print(f"  PDD separates                : {t2['pdd_separates']}")
    res["T2_averaging_loss"] = t2

    sweep = task_averaging_loss_ksweep(args.k_sweep, args.k_lat)
    print()
    print(f"  {'k':>6} {'AMD':>12} {'PDD':>10}  rows   1D-valid")
    for m in sweep:
        print(f"  {m['k']:>6} {m['amd_max_abs']:>12.3e} "
              f"{m['pdd_linf']:>10.4f}  {m['n_distinct_rows']}  "
              f"{m['reduction_to_1d_valid']}")
    res["T2_k_sweep"] = sweep

    # ── verdict ─────────────────────────────────────────────────────────────
    print()
    print("=" * 74)
    print("VERDICT")
    print(f"  chirality      : no block of R and not the PDD separates "
          f"a crystal from its enantiomorph  ({t1['degenerate']})")
    print(f"  averaging loss : AMD is degenerate ({t2['amd_degenerate']}) "
          f"while the PDD separates ({t2['pdd_separates']})")
    print("=" * 74)
    res["verdict"] = {
        "chirality_no_block_separates": bool(t1["degenerate"]),
        "averaging_loss_amd_degenerate": bool(t2["amd_degenerate"]),
        "averaging_loss_pdd_separates": bool(t2["pdd_separates"]),
    }

    args.figures_dir.mkdir(parents=True, exist_ok=True)
    out = args.figures_dir / f"e4_exact_degeneracies{args.tag}.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()

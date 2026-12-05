#!/usr/bin/env python3
"""
E2: Continuity and Lipschitz behaviour of R  (Theoretical Properties suite)
============================================================================
Manuscript reference: paper_v1.tex, Section "Continuity and Lipschitz
behaviour (E2)" (\\label{sec:continuity}).

Claim under test
----------------
E1 proved R is invariant to *relabelling* the unit cell. E2 must prove R is
*stable* to small physical changes: if atoms move slightly, R must move
slightly (Lipschitz continuity), and under uniform dilation only the scale
components may move (exact scale/shape split). Without this, two structures
differing by DFT-level noise could land arbitrarily far apart, and the metric
would be useless for near-duplicate detection (E7) or retrieval.

Why continuity is not automatic -- and where it breaks
------------------------------------------------------
The AMD blocks sort *scalar* distances (``np.sort``); order statistics are
1-Lipschitz, so a neighbour-shell crossing swaps *which* atom occupies slot j
while the *value* at slot j moves continuously -> the geometry block is
Lipschitz. The chemical block, however, is indexed by neighbour *identity*
(``fusion.py``: ``chem_dists[i, shell] = ||e_j - e_i||`` with j from the
neighbour list), so when two equidistant neighbours of different species swap
rank the value jumps by ||e_a - e_b||, an O(1) jump independent of the
perturbation size. That is exactly the artefact *multiplicity averaging*
corrects, by averaging chemical distances over each complete equidistant shell.

Tasks
-----
  T-A  Lipschitz sweep. 1,000 structures; perturb fractional coordinates by
       eps (10 log-spaced values in [1e-4, 5e-2], 20 seeds each); record
       ||dR_block||_inf and the ratio ||dR_block||/eps per block. Flat ratio
       vs eps => Lipschitz; ratio rising as eps->0 => a jump (discontinuity).

  T-B  Multiplicity averaging, before/after. The same sweep computes the
       chemical block with the correction ON and OFF, stratified by crystal
       symmetry (degenerate shells -- and hence the artefact -- only arise in
       high-symmetry crystals). Includes an isometry control on the repo's
       perovskite CIFs reproducing the supplementary's 0.85 -> 0.0 result.

  T-C  Dilation (scale/shape split). Uniform hydrostatic strain eta in
       [-5%, +5%] under both a0 and Lc normalisation. The normalised geometry
       blocks must be invariant (delta ~ 1e-15) and the retained scale scalars
       must track (1+eta) exactly. This validates the *implementation*, not the
       algebra: that the periodic neighbour search scales correctly, that shell
       sorting survives floating-point rounding, and that the scalars track.

Design notes (hazards deliberately avoided)
-------------------------------------------
  * We never call ``calculate_distance(standardize_cells=True)``: it invokes
    SpacegroupAnalyzer, whose symprec makes the cell jump discontinuously under
    perturbation and would swamp the measurement. Blocks are built directly
    from the submodule primitives.
  * ``chem_multiplicity_average`` is not plumbed through
    ``structure_to_rep_late_fusion``, so the "before" curve is unreachable via
    the public API. We call ``compute_amd_late_fusion`` directly -- the same
    ablation idiom used by ``e1_supercell_safety.compute_blocks``. No library
    edit is required.
  * Two distinct tolerances share the name ``tol``: the primitive-recovery
    coincidence tolerance (1e-4) and the shell-grouping tolerance (1e-3). They
    are kept separate here as ``tol_prim`` and ``tol_shell``.
  * The silent ``except: prim = cell`` fallback inside the library is
    replicated and *logged*, so recovery failures cannot hide.

Outputs: figures/e2_continuity.json  (+ e2_dilation results in the same file)
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
from pymatgen.core import Structure, Lattice

import e1_supercell_safety as e1  # reuse: load_sample, record_to_structure, _emb_dict
from xtaldist.amd import compute_amd
from xtaldist.augmented import build_augmented
from xtaldist.core import characteristic_length
from xtaldist.fusion import compute_amd_late_fusion
from xtaldist.gaussian import DEFAULT_SIGMAS, compute_gaussian_block
from xtaldist.io import structure_site_embeddings
from xtaldist.lattice import lattice_amd, primitive_lattice
from xtaldist.representation import structure_to_rep

warnings.filterwarnings("ignore")

_HERE = Path(__file__).parent
DEFAULT_FIGURES_DIR = _HERE / "figures"

# --- Task A: perturbation grid (manuscript: 10 log-spaced values, 20 seeds) ---
EPSILONS = np.logspace(np.log10(1e-4), np.log10(5e-2), 10)
N_SEEDS = 20

# --- Task C: dilation grid ------------------------------------------------
# The manuscript says "10 log-spaced steps" over eta in [-5%, +5%]; log spacing
# is undefined through zero, so we use 10 log-spaced *magnitudes* symmetric
# about zero (5 negative + 5 positive), which honours both the range and the
# log-spacing intent.
_ETA_MAG = np.logspace(np.log10(5e-4), np.log10(5e-2), 5)
ETAS = np.concatenate([-_ETA_MAG[::-1], _ETA_MAG])

# shell-grouping tolerances swept in Task B
SHELL_TOLS = [1e-4, 1e-3, 1e-2]

# space groups counted as "high symmetry" for the Task-B stratification:
# cubic + hexagonal + trigonal + tetragonal have many equidistant shells.
HIGH_SYM_MIN_NUMBER = 75  # spglib number >= 75 -> tetragonal and above


# ─────────────────────────────────────────────────────────────────────────────
# Block construction (bypasses the library's missing kwargs; see design notes)
# ─────────────────────────────────────────────────────────────────────────────
def compute_blocks(structure: Structure, k: int, k_lat: int,
                   tol_prim: float = 1e-4, tol_shell: float = 1e-3,
                   with_gaussian: bool = False) -> dict:
    """Named blocks of the late-fusion R for one structure.

    Returns a dict of 1-D arrays plus a ``_fallback`` flag recording whether
    primitive recovery raised (mirroring the library's silent fallback).
    """
    site_emb = structure_site_embeddings(structure, e1._emb_dict())

    # geometric AMD (w_chem = 0 => purely spatial)
    aug = build_augmented(structure.cart_coords, site_emb, 0.0)
    amd_geom = compute_amd(structure, aug, k, w_chem=0.0)

    # chemical AMD, correction ON and OFF (the T-B before/after pair)
    _, chem_on = compute_amd_late_fusion(
        structure, site_emb, 0.0, k=k,
        chem_multiplicity_average=True, tol=tol_shell)
    _, chem_off = compute_amd_late_fusion(
        structure, site_emb, 0.0, k=k,
        chem_multiplicity_average=False, tol=tol_shell)

    lc_geo = characteristic_length(structure)

    # primitive-lattice block (log the fallback rather than hiding it)
    fallback = False
    cell = np.asarray(structure.lattice.matrix, float)
    try:
        prim = primitive_lattice(
            cell, np.mod(np.asarray(structure.frac_coords, float), 1.0),
            [s.specie.symbol for s in structure], tol=tol_prim)
    except Exception:  # noqa: BLE001 -- mirrors representation.py's fallback
        prim = cell
        fallback = True
    amd_lat = lattice_amd(prim, k_lat)
    lc_lat = float(abs(np.linalg.det(prim)) ** (1.0 / 3.0))

    blocks = {
        "lc_geo": np.array([lc_geo]),
        "geo_shape": amd_geom / lc_geo,
        "chem_on": chem_on,
        "chem_off": chem_off,
        "lc_lat": np.array([lc_lat]),
        "lat_shape": amd_lat / lc_lat,
    }
    if with_gaussian:
        blocks["gaussian"] = compute_gaussian_block(
            structure, site_emb, lc_geo, sigmas=DEFAULT_SIGMAS)
    blocks["_fallback"] = fallback
    return blocks


BLOCK_NAMES = ["lc_geo", "geo_shape", "chem_on", "chem_off", "lc_lat", "lat_shape"]


def _dinf(a, b):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))


def perturb_fractional(structure: Structure, eps: float,
                       rng: np.random.Generator) -> tuple[Structure, float]:
    """Gaussian perturbation of FRACTIONAL coordinates by eps.

    Returns the perturbed structure and the RMS *Cartesian* displacement in
    Angstrom, so a physically meaningful Lipschitz constant can be quoted (the
    manuscript specifies eps in fractional units).
    """
    frac = np.asarray(structure.frac_coords, float)
    dfrac = rng.normal(0.0, eps, frac.shape)
    cart_disp = dfrac @ np.asarray(structure.lattice.matrix, float)
    rms_cart = float(np.sqrt(np.mean(np.sum(cart_disp ** 2, axis=1))))
    pert = Structure(structure.lattice, structure.species, frac + dfrac)
    return pert, rms_cart


# ─────────────────────────────────────────────────────────────────────────────
# Task A + B : perturbation sweep (per-structure worker)
# ─────────────────────────────────────────────────────────────────────────────
def evaluate_perturbation(args) -> dict:
    row, k, k_lat, seed, n_seeds, with_gaussian, tol_shell = args
    out = {"material_id": row["material_id"], "rows": [], "error": None,
           "n_fallback": 0}
    try:
        s0 = e1.record_to_structure(row)
        out["n_sites"] = len(s0)
        try:
            sg = s0.get_space_group_info(symprec=0.1)
            out["spacegroup"] = sg[0]
            out["sg_number"] = int(sg[1])
        except Exception:  # noqa: BLE001
            out["spacegroup"], out["sg_number"] = "unknown", -1

        b0 = compute_blocks(s0, k, k_lat, tol_shell=tol_shell,
                            with_gaussian=with_gaussian)
        out["n_fallback"] += int(b0["_fallback"])

        for eps in EPSILONS:
            for si in range(n_seeds):
                rng = np.random.default_rng(seed * 1000 + si)
                pert, rms_cart = perturb_fractional(s0, float(eps), rng)
                b1 = compute_blocks(pert, k, k_lat, tol_shell=tol_shell,
                                    with_gaussian=with_gaussian)
                out["n_fallback"] += int(b1["_fallback"])
                rec = {"eps": float(eps), "rms_cart": rms_cart}
                for name in BLOCK_NAMES:
                    rec[name] = _dinf(b1[name], b0[name])
                if with_gaussian:
                    rec["gaussian"] = _dinf(b1["gaussian"], b0["gaussian"])
                out["rows"].append(rec)
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Task C : dilation (per-structure worker)
# ─────────────────────────────────────────────────────────────────────────────
def evaluate_dilation(args) -> dict:
    row, k, k_lat = args
    out = {"material_id": row["material_id"], "rows": [], "error": None,
           "n_exception": 0}
    try:
        s0 = e1.record_to_structure(row)
        for norm in ("a0", "Lc"):
            r0 = structure_to_rep(s0, k=k, k_lat=k_lat, with_metadata=False,
                                  normalization=norm)
            for eta in ETAS:
                try:
                    scaled = Structure(
                        Lattice(np.asarray(s0.lattice.matrix, float) * (1.0 + eta)),
                        s0.species, s0.frac_coords)
                    r1 = structure_to_rep(scaled, k=k, k_lat=k_lat,
                                          with_metadata=False, normalization=norm)
                    out["rows"].append({
                        "norm": norm,
                        "eta": float(eta),
                        # normalised (shape) blocks must be invariant
                        "d_crystal_shape": _dinf(r1.crystal_shape, r0.crystal_shape),
                        "d_lattice_shape": _dinf(r1.lattice_shape, r0.lattice_shape),
                        # scale scalars must track (1+eta) exactly
                        "track_err_crystal": abs(r1.a0 / (r0.a0 * (1 + eta)) - 1.0),
                        "track_err_lattice": abs(r1.a0_lat / (r0.a0_lat * (1 + eta)) - 1.0),
                    })
                except Exception as exc:  # noqa: BLE001 -- neighbour-search failure
                    out["n_exception"] += 1
                    out["rows"].append({"norm": norm, "eta": float(eta),
                                        "exception": type(exc).__name__})
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Task B extra : isometry control on the repo's perovskite CIFs
# ─────────────────────────────────────────────────────────────────────────────
def isometry_control(k: int = 100) -> dict:
    """Reproduce the supplementary's tie-break artefact under pure isometry.

    A rotation+translation must leave AMD_chem unchanged. Without multiplicity
    averaging the tie-break order changes and AMD_chem moves; with it, it does
    not. Reported as max|dAMD_chem| over the repo's perovskite CIFs.
    """
    import glob
    from scipy.spatial.transform import Rotation

    res = {"structures": [], "max_off": 0.0, "max_on": 0.0}
    cifs = sorted(glob.glob(str(_HERE / ".." / ".." / "tests" / "cifs" / "*" / "*.cif")))
    rng = np.random.default_rng(0)
    for path in cifs:
        try:
            s0 = Structure.from_file(path)
            emb = structure_site_embeddings(s0, e1._emb_dict())
            _, on0 = compute_amd_late_fusion(s0, emb, 0.0, k=k,
                                             chem_multiplicity_average=True)
            _, off0 = compute_amd_late_fusion(s0, emb, 0.0, k=k,
                                              chem_multiplicity_average=False)
            # random rigid rotation of the cell + fractional shift (an isometry)
            Rot = Rotation.random(random_state=int(rng.integers(1e6))).as_matrix()
            shift = rng.random(3)
            iso = Structure(
                Lattice(np.asarray(s0.lattice.matrix, float) @ Rot.T),
                s0.species, np.mod(np.asarray(s0.frac_coords, float) + shift, 1.0))
            emb1 = structure_site_embeddings(iso, e1._emb_dict())
            _, on1 = compute_amd_late_fusion(iso, emb1, 0.0, k=k,
                                             chem_multiplicity_average=True)
            _, off1 = compute_amd_late_fusion(iso, emb1, 0.0, k=k,
                                              chem_multiplicity_average=False)
            d_on, d_off = _dinf(on1, on0), _dinf(off1, off0)
            res["structures"].append({
                "cif": Path(path).parent.name + "/" + Path(path).name,
                "formula": s0.composition.reduced_formula,
                "spacegroup": s0.get_space_group_info(symprec=0.1)[0],
                "max_dchem_on": d_on, "max_dchem_off": d_off})
            res["max_on"] = max(res["max_on"], d_on)
            res["max_off"] = max(res["max_off"], d_off)
        except Exception as exc:  # noqa: BLE001
            res["structures"].append({"cif": path, "error": str(exc)})
    return res


# ─────────────────────────────────────────────────────────────────────────────
# Aggregation
# ─────────────────────────────────────────────────────────────────────────────
def aggregate_perturbation(records, with_gaussian: bool) -> dict:
    names = list(BLOCK_NAMES) + (["gaussian"] if with_gaussian else [])
    # per-eps aggregation, overall and split by symmetry
    by_eps = {}
    by_eps_sym = {"high": {}, "low": {}}
    n_struct = n_fallback = 0
    for rec in records:
        if rec.get("error"):
            continue
        n_struct += 1
        n_fallback += rec.get("n_fallback", 0)
        sym = "high" if rec.get("sg_number", -1) >= HIGH_SYM_MIN_NUMBER else "low"
        for r in rec["rows"]:
            key = f"{r['eps']:.6g}"
            for store in (by_eps, by_eps_sym[sym]):
                d = store.setdefault(key, {n: [] for n in names})
                d.setdefault("rms_cart", [])
                for n in names:
                    d[n].append(r[n])
                d["rms_cart"].append(r["rms_cart"])

    def summarize(store):
        out = {}
        for key, d in store.items():
            eps = float(key)
            entry = {"eps": eps, "n": len(d[names[0]]),
                     "rms_cart_median": float(np.median(d["rms_cart"]))}
            for n in names:
                a = np.asarray(d[n], float)
                entry[n] = {
                    "median_abs": float(np.median(a)),
                    "median_ratio": float(np.median(a / eps)),
                    "p99_ratio": float(np.percentile(a / eps, 99)),
                    "max_abs": float(np.max(a)),
                }
            out[key] = entry
        return dict(sorted(out.items(), key=lambda kv: float(kv[0])))

    return {
        "n_structures": n_struct,
        "n_recovery_fallback": n_fallback,
        "blocks": names,
        "overall": summarize(by_eps),
        "by_symmetry": {s: summarize(v) for s, v in by_eps_sym.items()},
    }


def aggregate_dilation(records) -> dict:
    acc = {}
    n_exc = 0
    for rec in records:
        if rec.get("error"):
            continue
        n_exc += rec.get("n_exception", 0)
        for r in rec["rows"]:
            if "exception" in r:
                continue
            key = f"{r['norm']}|{r['eta']:.6g}"
            d = acc.setdefault(key, {"norm": r["norm"], "eta": r["eta"],
                                     "d_crystal_shape": [], "d_lattice_shape": [],
                                     "track_err_crystal": [], "track_err_lattice": []})
            for f in ("d_crystal_shape", "d_lattice_shape",
                      "track_err_crystal", "track_err_lattice"):
                d[f].append(r[f])
    table = {}
    for key, d in acc.items():
        entry = {"norm": d["norm"], "eta": d["eta"], "n": len(d["d_crystal_shape"])}
        for f in ("d_crystal_shape", "d_lattice_shape",
                  "track_err_crystal", "track_err_lattice"):
            a = np.asarray(d[f], float)
            entry[f] = {"median": float(np.median(a)), "max": float(np.max(a))}
        table[key] = entry
    worst_shape = max((max(v["d_crystal_shape"]["max"], v["d_lattice_shape"]["max"])
                       for v in table.values()), default=float("nan"))
    worst_track = max((max(v["track_err_crystal"]["max"], v["track_err_lattice"]["max"])
                       for v in table.values()), default=float("nan"))
    return {"n_exception": n_exc, "table": table,
            "worst_shape_delta": worst_shape, "worst_track_err": worst_track}


# ─────────────────────────────────────────────────────────────────────────────
# main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="E2: continuity / Lipschitz of R")
    ap.add_argument("--parquet", type=Path, default=e1.DEFAULT_PARQUET)
    ap.add_argument("--n-structures", type=int, default=1000)
    ap.add_argument("--n-seeds", type=int, default=N_SEEDS)
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--k-lat", type=int, default=100)
    ap.add_argument("--tol-shell", type=float, default=1e-3,
                    help="shell-grouping tolerance for multiplicity averaging")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--gaussian-subsample", type=int, default=200,
                    help="structures for the (expensive) Gaussian-block sweep; 0 to skip")
    ap.add_argument("--dilation-structures", type=int, default=1000)
    ap.add_argument("--shell-tol-sweep", action="store_true",
                    help="also sweep the shell-grouping tolerance (Task B)")
    ap.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    ap.add_argument("--tag", type=str, default="")
    args = ap.parse_args()
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    def run(tasks, fn):
        if args.n_jobs == 1:
            return [fn(t) for t in tasks]
        import multiprocessing as mp
        with mp.Pool(args.n_jobs) as pool:
            return pool.map(fn, tasks, chunksize=1)

    t0 = time.time()
    rows = e1.load_sample(args.parquet, args.n_structures, args.seed)
    print(f"[E2] loaded {len(rows)} structures")

    # ---- Task A + B : perturbation sweep (cheap blocks) ----
    t = time.time()
    tasks = [(row, args.k, args.k_lat, args.seed + i, args.n_seeds, False,
              args.tol_shell) for i, row in enumerate(rows)]
    recs = run(tasks, evaluate_perturbation)
    pert = aggregate_perturbation(recs, with_gaussian=False)
    n_eval = len(rows) * len(EPSILONS) * args.n_seeds
    print(f"[E2] Task A/B: {n_eval} perturbation evaluations in {time.time()-t:.1f}s")

    # ---- Task A : Gaussian block on a subsample (14x more expensive) ----
    gauss = None
    if args.gaussian_subsample > 0:
        t = time.time()
        sub = rows[:args.gaussian_subsample]
        gtasks = [(row, args.k, args.k_lat, args.seed + i, max(2, args.n_seeds // 4),
                   True, args.tol_shell) for i, row in enumerate(sub)]
        grecs = run(gtasks, evaluate_perturbation)
        gauss = aggregate_perturbation(grecs, with_gaussian=True)
        print(f"[E2] Task A (gaussian, n={len(sub)}): {time.time()-t:.1f}s")

    # ---- Task B : shell-tolerance sweep (optional) ----
    tol_sweep = {}
    if args.shell_tol_sweep:
        for ts in SHELL_TOLS:
            sub = rows[:min(100, len(rows))]
            ttasks = [(row, args.k, args.k_lat, args.seed + i, 4, False, ts)
                      for i, row in enumerate(sub)]
            tol_sweep[f"{ts:g}"] = aggregate_perturbation(
                run(ttasks, evaluate_perturbation), with_gaussian=False)
        print(f"[E2] Task B: shell-tolerance sweep over {SHELL_TOLS}")

    # ---- Task B : isometry control ----
    iso = isometry_control(k=args.k)
    print(f"[E2] Task B isometry control: max|dAMD_chem| "
          f"OFF={iso['max_off']:.4f}  ON={iso['max_on']:.4f}")

    # ---- Task C : dilation ----
    t = time.time()
    drows = rows[:args.dilation_structures]
    dtasks = [(row, args.k, args.k_lat) for row in drows]
    dil = aggregate_dilation(run(dtasks, evaluate_dilation))
    print(f"[E2] Task C: {len(drows)*len(ETAS)*2} dilation evaluations "
          f"in {time.time()-t:.1f}s")

    results = {
        "experiment": "E2_continuity",
        "config": {
            "parquet": str(args.parquet), "split": args.parquet.stem,
            "n_structures": args.n_structures, "n_seeds": args.n_seeds,
            "k": args.k, "k_lat": args.k_lat, "tol_shell": args.tol_shell,
            "epsilons": EPSILONS.tolist(), "etas": ETAS.tolist(),
            "gaussian_subsample": args.gaussian_subsample,
            "dilation_structures": len(drows),
            "high_sym_min_number": HIGH_SYM_MIN_NUMBER,
            "wall_time_s": round(time.time() - t0, 1),
        },
        "task_A_B_perturbation": pert,
        "task_A_gaussian": gauss,
        "task_B_shell_tol_sweep": tol_sweep,
        "task_B_isometry_control": iso,
        "task_C_dilation": dil,
    }
    out = args.figures_dir / f"e2_continuity{args.tag}.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"[E2] wrote {out}")

    # ---- console summary ----
    print("\n===== E2 SUMMARY =====")
    print(f"structures: {pert['n_structures']}  "
          f"recovery fallbacks: {pert['n_recovery_fallback']}")
    print("\n[T-A] median ||dBlock||/eps   (flat => Lipschitz; rising as eps->0 => jump)")
    keys = list(pert["overall"].keys())
    hdr = f"{'eps':>10} | " + " | ".join(f"{n:>10}" for n in pert["blocks"])
    print(hdr)
    for key in keys:
        e = pert["overall"][key]
        print(f"{e['eps']:10.2e} | " +
              " | ".join(f"{e[n]['median_ratio']:10.3f}" for n in pert["blocks"]))
    print("\n[T-B] isometry control (perovskite CIFs): "
          f"max|dAMD_chem| OFF={iso['max_off']:.4f} -> ON={iso['max_on']:.4f}")
    print(f"\n[T-C] dilation: worst normalised-shape delta={dil['worst_shape_delta']:.2e}  "
          f"worst scale-tracking error={dil['worst_track_err']:.2e}  "
          f"exceptions={dil['n_exception']}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
E5 Task 1: Schiemann lattice recovery.

For each of 700 structures (100 per crystal system), compute the primitive
lattice AMD, then attempt to recover the cell via ``recover_lattice``.

Primary success metric: residual (L2 distance between AMD vectors).
Secondary metric: Gram matrix eigenvalue comparison (rotation/permutation
invariant).
Diagnostic: Niggli-reduced cell parameter comparison (may differ for
 equivalent lattices due to Niggli branch choices).

Usage:
    python run_task1.py [--n-per-system 100] [--k 50] [--seed 42]
                        [--checkpoint-dir results/] [--resume]
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import os
import queue
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Ensure xtaldist and local modules are importable
_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent.parent.parent / "xtaldist-dev" / "src"
sys.path.insert(0, str(_SRC))
sys.path.insert(0, str(_HERE.parent.parent))

from xtaldist.lattice import (  # noqa: E402
    primitive_lattice, lattice_amd, recover_lattice, InsufficientSpectrumError,
)

from common.data_loading import (  # noqa: E402
    load_metadata,
    stratified_sample_by_crystal_system,
    load_selected_structures,
    row_to_structure,
)

logger = logging.getLogger("task1")


def _pool_worker(task_q, res_q, k, n_shell, n_random, k_seed, use_volume=False):
    """Worker: one structure at a time; reports start and result so the parent can kill a stuck one."""
    for row in iter(task_q.get, None):
        res_q.put(("start", os.getpid(), {c: row[c] for c in ("material_id", "crystal_system", "sg_number")}))
        res_q.put(("done", os.getpid(), process_one(row, k, n_shell, n_random, k_seed=k_seed, use_volume=use_volume)))


def _timeout_row(meta: dict, wall: float) -> dict:
    nan = np.nan
    row = {"material_id": meta["material_id"], "crystal_system": meta["crystal_system"],
           "sg_number": meta["sg_number"], "n_atoms": nan, "residual": nan, "niggli_error": nan,
           "k_amd": nan, "retry_used": False, "anisotropy_ratio": nan,
           "failure_stage": "timeout", "failure_detail": f"killed after {wall:.0f} s wall"}
    for pre in ("true_", "rec_"):
        for q in ("a", "b", "c", "alpha", "beta", "gamma"):
            row[pre + q] = nan
    row["time_s"] = wall
    return row


def process_one(row, k: int, n_shell: int, n_random: int,
                per_struct_timeout: int = 15, k_seed: int = 400, use_volume: bool = False) -> dict:
    """Process a single structure: compute primitive AMD, recover lattice, compare.

    A per-structure time budget (default 15s) is passed to recover_lattice
    as a soft deadline checked between optimization seeds. Structures that
    converge typically finish in <10s; the budget prevents runaway.
    """
    t0 = time.time()
    mid = row["material_id"]
    failure_stage = None
    failure_detail = None
    try:
        struct = row_to_structure(row)
        cell = np.array(struct.lattice.matrix, dtype=float)
        frac = np.array(struct.frac_coords, dtype=float)
        species = [str(s) for s in struct.species]

        try:
            true_prim = primitive_lattice(cell, frac, species)
        except Exception as e:
            failure_stage = "primitive_lattice"
            failure_detail = f"{type(e).__name__}: {e}"
            raise

        # Use a large AMD for combinatorial seed generation (captures
        # anisotropic cross-terms like |a+-c|) but evaluate the loss with
        # the original k to keep the optimization landscape smooth.
        try:
            amd_lat = lattice_amd(true_prim, k=k_seed)
        except Exception as e:
            failure_stage = "lattice_amd"
            failure_detail = f"{type(e).__name__}: {e}"
            raise

        retry_used = False
        # 2026-12-09 (--volume): the primitive volume, stored in R as lc_lat**3, passed as the decoder does
        vol = float(abs(np.linalg.det(true_prim))) if use_volume else None
        try:
            rec_cell, residual = recover_lattice(
                amd_lat, n_shell=n_shell, n_random=n_random, seed=0,
                time_budget=per_struct_timeout, k_loss=k, volume=vol,
            )
        except InsufficientSpectrumError:
            logger.info(f"RETRY {mid}: InsufficientSpectrumError, retrying with n_random=200, max_comb=1000, k_loss=100")
            rec_cell, residual = recover_lattice(
                amd_lat, n_shell=n_shell, n_random=200, seed=0,
                max_comb_seeds=1000, time_budget=per_struct_timeout * 2,
                k_loss=min(100, k_seed), volume=vol,
            )
            retry_used = True
        except Exception as e:
            failure_stage = "recover_lattice"
            failure_detail = f"{type(e).__name__}: {e}"
            raise

        if not retry_used and residual >= 1e-2:
            logger.info(f"RETRY {mid}: residual={residual:.2e}, retrying with n_random=200, max_comb=1000, k_loss=100")
            rec_cell2, residual2 = recover_lattice(
                amd_lat, n_shell=n_shell, n_random=200, seed=0,
                max_comb_seeds=1000, time_budget=per_struct_timeout * 2,
                k_loss=min(100, k_seed), volume=vol,
            )
            if residual2 < residual:
                rec_cell, residual = rec_cell2, residual2
            retry_used = True

        k_amd = k_seed

        true_niggli = niggli_reduce(true_prim)
        rec_niggli = niggli_reduce(rec_cell)

        true_params = cell_to_params(true_niggli)
        rec_params = cell_to_params(rec_niggli)
        niggli_err = max_rel_error(true_params, rec_params)

        # Anisotropy ratio: max/min axis length (helps diagnose failures)
        aniso_ratio = float(max(true_params[:3]) / min(true_params[:3]))

        # Log high-residual cases with diagnostic detail
        if residual >= 1e-2:
            logger.warning(
                f"HIGH RESIDUAL {mid} (cs={row['crystal_system']}, "
                f"sg={row['sg_number']}, aniso={aniso_ratio:.1f}): "
                f"residual={residual:.2e}\n"
                f"  true  a,b,c={true_params[:3]}  angles={true_params[3:]}\n"
                f"  rec   a,b,c={rec_params[:3]}  angles={rec_params[3:]}\n"
                f"  true AMD[:10]={amd_lat[:10]}\n"
                f"  rec  AMD[:10]={lattice_amd(rec_cell, k=min(k_seed, 10))[:10]}"
            )

        return {
            "material_id": mid,
            "crystal_system": row["crystal_system"],
            "sg_number": row["sg_number"],
            "n_atoms": len(species),
            "residual": float(residual),
            "niggli_error": niggli_err,
            "k_amd": k_amd,
            "retry_used": retry_used,
            "anisotropy_ratio": aniso_ratio,
            "failure_stage": "",
            "failure_detail": "",
            "true_a": true_params[0], "true_b": true_params[1], "true_c": true_params[2],
            "true_alpha": true_params[3], "true_beta": true_params[4], "true_gamma": true_params[5],
            "rec_a": rec_params[0], "rec_b": rec_params[1], "rec_c": rec_params[2],
            "rec_alpha": rec_params[3], "rec_beta": rec_params[4], "rec_gamma": rec_params[5],
            "time_s": time.time() - t0,
        }
    except Exception as e:
        stage = failure_stage or "unknown"
        detail = failure_detail or f"{type(e).__name__}: {e}"
        logger.error(f"FAILED {mid} at stage={stage}: {detail}")
        return {
            "material_id": mid,
            "crystal_system": row["crystal_system"],
            "sg_number": row["sg_number"],
            "n_atoms": len(row.get("atomic_numbers", [])),
            "residual": np.nan,
            "niggli_error": np.nan,
            "k_amd": np.nan,
            "retry_used": False,
            "anisotropy_ratio": np.nan,
            "failure_stage": stage,
            "failure_detail": detail,
            "true_a": np.nan, "true_b": np.nan, "true_c": np.nan,
            "true_alpha": np.nan, "true_beta": np.nan, "true_gamma": np.nan,
            "rec_a": np.nan, "rec_b": np.nan, "rec_c": np.nan,
            "rec_alpha": np.nan, "rec_beta": np.nan, "rec_gamma": np.nan,
            "time_s": time.time() - t0,
        }


def niggli_reduce(cell: np.ndarray) -> np.ndarray:
    """Niggli-reduce a 3x3 cell (rows are lattice vectors).

    Returns the reduced cell as a 3x3 array.
    """
    from pymatgen.core import Lattice
    lat = Lattice(cell)
    reduced = lat.get_niggli_reduced_lattice()
    return np.array(reduced.matrix)


def cell_to_params(cell: np.ndarray) -> np.ndarray:
    """Extract (a, b, c, alpha, beta, gamma) from a 3x3 cell."""
    a = np.linalg.norm(cell[0])
    b = np.linalg.norm(cell[1])
    c = np.linalg.norm(cell[2])
    alpha = np.degrees(np.arccos(np.clip(np.dot(cell[1], cell[2]) / (b * c), -1, 1)))
    beta = np.degrees(np.arccos(np.clip(np.dot(cell[0], cell[2]) / (a * c), -1, 1)))
    gamma = np.degrees(np.arccos(np.clip(np.dot(cell[0], cell[1]) / (a * b), -1, 1)))
    return np.array([a, b, c, alpha, beta, gamma])


def max_rel_error(true_params: np.ndarray, rec_params: np.ndarray) -> float:
    """Max relative error between two sets of lattice parameters."""
    denom = np.maximum(np.abs(true_params), 1e-10)
    return float(np.max(np.abs(true_params - rec_params) / denom))


def main():
    parser = argparse.ArgumentParser(description="E5 Task 1: Schiemann lattice recovery")
    parser.add_argument("--n-per-system", type=int, default=100)
    parser.add_argument("--k", type=int, default=50, help="Number of lattice AMD shells")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-shell", type=int, default=4, help="Shell radius for recover_lattice")
    parser.add_argument("--n-random", type=int, default=100, help="Random seeds for recover_lattice")
    parser.add_argument("--checkpoint-dir", type=str, default="results")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--volume", action="store_true",
                        help="pass the primitive volume (lc_lat**3 of R) to recover_lattice, as the decoder does")
    parser.add_argument("--n-jobs", type=int, default=1, help="Number of parallel workers")
    parser.add_argument("--wall-per-structure", type=float, default=300.0,
                        help="kill and record as timeout after this many seconds on one structure")
    parser.add_argument("--k-seed", type=int, default=400,
                        help="lattice-vector lengths used for combinatorial seeding (k=50 loss is --k)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    ckpt_dir = Path(args.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    csv_path = ckpt_dir / "task1_results.csv"

    # Resume: load existing results
    done_ids: set[str] = set()
    if csv_path.exists() and not args.resume:
        raise SystemExit(f"{csv_path} exists; pass --resume or choose another --checkpoint-dir")
    if args.resume and csv_path.exists():
        existing = pd.read_csv(csv_path)
        done_ids = set(existing["material_id"].values)
        logger.info(f"Resuming: {len(done_ids)} structures already processed")

    # Step 1: Load metadata and stratified sample
    logger.info("Loading metadata ...")
    meta = load_metadata()
    sample = stratified_sample_by_crystal_system(meta, n_per_system=args.n_per_system, seed=args.seed)
    logger.info(f"Sampled {len(sample)} structures")

    # Step 2: Load heavy coordinate data
    heavy = load_selected_structures(sample)
    logger.info(f"Loaded {len(heavy)} structures with coordinates")

    # Step 3: Process structures in parallel
    # Convert to plain dicts — pandas Series pickling is very slow with loky
    t_start = time.time()
    todo = [row.to_dict() for _, row in heavy.iterrows() if row["material_id"] not in done_ids]
    logger.info(f"Processing {len(todo)} structures with {args.n_jobs} workers")

    # Watchdog pool: a signal cannot interrupt a structure stuck inside compiled code,
    # so each worker is a process the parent kills after --wall-per-structure seconds.
    ctx = mp.get_context("fork")
    task_q, res_q = ctx.Queue(), ctx.Queue()
    for row in todo:
        task_q.put(row)

    def spawn():
        pr = ctx.Process(target=_pool_worker,
                         args=(task_q, res_q, args.k, args.n_shell, args.n_random, args.k_seed, args.volume))
        pr.start()
        return pr

    procs = {pr.pid: pr for pr in (spawn() for _ in range(min(args.n_jobs, max(1, len(todo)))))}
    running: dict[int, tuple[dict, float]] = {}
    all_results, pending = [], []

    def flush():
        if pending:
            pd.DataFrame(pending).to_csv(csv_path, mode="a", header=not csv_path.exists(), index=False)
            logger.info(f"  [{len(done_ids) + len(all_results)}/{len(heavy)}] "
                        f"{pending[-1]['material_id']} | {time.time() - t_start:.0f}s elapsed")
            pending.clear()

    while len(all_results) < len(todo):
        try:
            kind, pid, payload = res_q.get(timeout=5)
            if kind == "start":
                running[pid] = (payload, time.time())
            elif pid in procs:  # ignore a result racing with a kill
                running.pop(pid, None)
                all_results.append(payload); pending.append(payload)
        except queue.Empty:
            pass
        now = time.time()
        for pid, (meta, t0) in list(running.items()):
            if now - t0 > args.wall_per_structure:
                logger.error(f"TIMEOUT {meta['material_id']} after {now - t0:.0f}s; killing worker {pid}")
                procs[pid].kill(); procs[pid].join(); del procs[pid]; del running[pid]
                row = _timeout_row(meta, now - t0)
                all_results.append(row); pending.append(row)
                pr = spawn(); procs[pr.pid] = pr
        for pid, pr in list(procs.items()):
            if not pr.is_alive() and pid in running:  # worker crashed on this structure
                meta, t0 = running.pop(pid); del procs[pid]
                logger.error(f"WORKER DIED on {meta['material_id']}")
                row = _timeout_row(meta, now - t0); row["failure_stage"] = "worker_died"
                all_results.append(row); pending.append(row)
                npr = spawn(); procs[npr.pid] = npr
        if len(pending) >= 64:
            flush()
    flush()
    for _ in procs:
        task_q.put(None)
    for pr in procs.values():
        pr.join(timeout=30)

    # Combine with existing results for summary
    df = pd.DataFrame(all_results)
    if not df.empty and args.resume and csv_path.exists():
        df = pd.read_csv(csv_path)
    elif df.empty and csv_path.exists():
        df = pd.read_csv(csv_path)

    if not df.empty:
        # Summary — primary metric: residual
        residual_threshold = 1e-2
        logger.info("=" * 60)
        logger.info(f"Total structures: {len(df)}")
        logger.info(f"--- Primary metric: residual (AMD L2 distance) ---")
        valid_res = df['residual'].dropna()
        logger.info(f"  Mean residual: {valid_res.mean():.2e}")
        logger.info(f"  Median residual: {valid_res.median():.2e}")
        logger.info(f"  Max residual: {valid_res.max():.2e}")
        n_recovered = (df['residual'] < residual_threshold).sum()
        logger.info(f"  Recovered (residual<{residual_threshold:.0e}): {n_recovered}/{len(df)} ({100*n_recovered/len(df):.1f}%)")
        logger.info(f"  Failures (NaN): {df['residual'].isna().sum()}")

        # Diagnostic: Niggli parameter error
        logger.info(f"--- Diagnostic: Niggli parameter error ---")
        valid_niggli = df['niggli_error'].dropna()
        logger.info(f"  Mean niggli_error: {valid_niggli.mean():.2e}")
        logger.info(f"  Median niggli_error: {valid_niggli.median():.2e}")

        logger.info(f"Total time: {(time.time() - t_start)/60:.1f} min")

        # Per crystal system
        for cs in df["crystal_system"].unique():
            sub = df[df["crystal_system"] == cs]
            sub_valid = sub[sub['residual'].notna()]
            n_rec = (sub['residual'] < residual_threshold).sum()
            logger.info(
                f"  {cs:15s}: n={len(sub):3d}  recovered={n_rec:3d}  "
                f"med_residual={sub_valid['residual'].median():.2e}"
            )

        # Detailed failure listing
        failed = df[df['residual'].isna() | (df['residual'] >= residual_threshold)]
        if len(failed) > 0:
            logger.info("=" * 60)
            logger.info(f"DETAILED FAILURE LIST ({len(failed)} structures):")
            for _, r in failed.iterrows():
                mid = r['material_id']
                cs = r['crystal_system']
                sg = r['sg_number']
                res = r['residual']
                stage = r.get('failure_stage', '')
                detail = r.get('failure_detail', '')
                aniso = r.get('anisotropy_ratio', np.nan)
                if np.isnan(res):
                    logger.info(
                        f"  {mid} | cs={cs} sg={sg} | NaN | "
                        f"stage={stage} | {detail}"
                    )
                else:
                    logger.info(
                        f"  {mid} | cs={cs} sg={sg} | residual={res:.2e} | "
                        f"aniso={aniso:.1f} | "
                        f"true(a,b,c)=({r['true_a']:.3f},{r['true_b']:.3f},{r['true_c']:.3f}) "
                        f"rec(a,b,c)=({r['rec_a']:.3f},{r['rec_b']:.3f},{r['rec_c']:.3f})"
                    )


if __name__ == "__main__":
    main()

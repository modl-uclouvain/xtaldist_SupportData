#!/usr/bin/env python3
"""
Shared parallel runner for E9/E10/E11 linearity experiments.

Each pair is an independent unit of work (11 interpolation points each).
Pairs are processed with joblib.Parallel (loky backend) and checkpointed
in batches to a CSV — resumable via --resume.

Worker import contract: loky workers must be able to import common.runner,
common.interpolation, common.delta, and xtaldist.*.  This is guaranteed by
the PYTHONPATH export in submit_all.sh (loky propagates the parent's
sys.path, and PYTHONPATH covers fresh spawns).
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd
from joblib import Parallel, delayed

from common.interpolation import (  # noqa: E402
    standardize_pair,
    interpolate_solid_solution,
    interpolate_distortion,
    interpolate_alchemical,
    time_limit,
)
from common.delta import compute_deltas  # noqa: E402
from common.representations import get_rep  # noqa: E402

logger = logging.getLogger("runner")

X_VALUES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

_INTERPOLATE = {
    "e9": interpolate_solid_solution,
    "e10": interpolate_distortion,
    "e11": interpolate_alchemical,
}
# E10 pairs are genuinely different polymorphs — StructureMatcher would
# reject them all, so go straight to Hungarian mapping.
_SKIP_SM = {"e9": False, "e10": True, "e11": False}


def _row(pid: str, pair: dict, x: float, t0: float,
         deltas: dict) -> dict:
    return {
        "pair_id": pid,
        "x": x,
        "material_id_0": pair["material_id_0"],
        "material_id_1": pair["material_id_1"],
        "sg_0": pair["sg_0"],
        "sg_1": pair.get("sg_1", pair["sg_0"]),
        "n_atoms": pair["n_atoms"],
        "time_s": time.time() - t0,
        **deltas,
    }


def process_pair(pair: dict, struct_dicts: dict, task: str, k: int,
                 per_rep_timeout: int = 30,
                 representation: str = "late_fusion") -> list[dict]:
    """Process one pair end-to-end; returns one result row per x value.

    Parameters
    ----------
    pair         : plain dict from the pairs CSV row
    struct_dicts : {(split, row_idx): pymatgen Structure.as_dict()}
    task         : "e9" | "e10" | "e11"
    k            : AMD neighbor count (also block dim for the random null)
    per_rep_timeout : seconds allowed per representation call
    representation : name from common.representations.REPRESENTATION_NAMES

    Returns [] on failure (missing structure, mapping failure, endmember
    timeout).  Individual x-values that time out or produce unphysical
    lattices are simply omitted from the returned rows.
    """
    from pymatgen.core import Structure

    pid = pair["pair_id"]
    t0 = time.time()
    rows: list[dict] = []
    try:
        d0 = struct_dicts.get((pair["split_0"], int(pair["row_idx_0"])))
        d1 = struct_dicts.get((pair["split_1"], int(pair["row_idx_1"])))
        if d0 is None or d1 is None:
            logger.warning(f"  {pid}: missing structure")
            return rows
        s0 = Structure.from_dict(d0)
        s1 = Structure.from_dict(d1)

        ps0, ps1, perm = standardize_pair(s0, s1, skip_sm=_SKIP_SM[task])
        if perm is None:
            logger.warning(f"  {pid}: mapping failed")
            return rows

        rep = get_rep(representation, k)
        interp_fn = _INTERPOLATE[task]

        # ps1 is already reordered by standardize_pair; pass perm=None
        # to interp_fn to avoid a double permutation.
        # Compute R(0) and R(1) from the *interpolated* endpoints, not the
        # raw standardised structures.  For E10 the path goes through ps0 and
        # ps1, so this is equivalent.  For E9/E11 the path endpoint at x=1
        # has s0's coords + s1's species, which differs from ps1 — using the
        # interpolated endpoint ensures δ=0 at both endpoints by construction.
        s_end0 = interp_fn(ps0, ps1, 0.0, None)
        s_end1 = interp_fn(ps0, ps1, 1.0, None)
        if s_end0 is None or s_end1 is None:
            logger.warning(f"  {pid}: endpoint interpolation failed")
            return rows

        if getattr(rep, "supports_batch", False):
            # Batch path (e.g. Roost reloads its checkpoint per call):
            # one batched call for endpoints + all interpolated structures.
            x_list, s_x_list = [], []
            for x in X_VALUES:
                s_x = interp_fn(ps0, ps1, x, None)
                if s_x is not None:
                    x_list.append(x)
                    s_x_list.append(s_x)
            try:
                with time_limit(per_rep_timeout * (2 + len(s_x_list))):
                    all_blocks = rep.blocks_batch([s_end0, s_end1] + s_x_list)
            except TimeoutError:
                logger.warning(f"  {pid}: batched rep timeout")
                return rows
            blocks_0, blocks_1 = all_blocks[0], all_blocks[1]
            for x, blocks_x in zip(x_list, all_blocks[2:]):
                rows.append(_row(pid, pair, x, t0,
                                 compute_deltas(blocks_x, blocks_0, blocks_1, x)))
            return rows

        try:
            with time_limit(per_rep_timeout):
                blocks_0 = rep.blocks(s_end0)
            with time_limit(per_rep_timeout):
                blocks_1 = rep.blocks(s_end1)
        except TimeoutError:
            logger.warning(f"  {pid}: endmember rep timeout")
            return rows

        for x in X_VALUES:
            s_x = interp_fn(ps0, ps1, x, None)
            if s_x is None:
                continue
            try:
                with time_limit(per_rep_timeout):
                    blocks_x = rep.blocks(s_x)
            except TimeoutError:
                continue
            rows.append(_row(pid, pair, x, t0,
                             compute_deltas(blocks_x, blocks_0, blocks_1, x)))
    except Exception as e:
        logger.error(f"  {pid}: failed: {type(e).__name__}: {e}")
    return rows


def run_experiment(task: str, pairs_csv: str, ckpt_dir: str, k: int,
                   max_pairs: int, resume: bool, n_jobs: int,
                   per_rep_timeout: int = 30,
                   representation: str = "late_fusion") -> None:
    """Load pairs + structures, process in parallel with batch checkpointing.

    ``representation`` selects the representation plug-in (see
    common.representations).  The default "late_fusion" writes to
    {task}_results.csv (backwards compatible); baselines write to
    {task}_results_{representation}.csv.
    """
    from common.data_loading import load_selected_structures, row_to_structure

    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if representation == "late_fusion":
        csv_path = ckpt_dir / f"{task}_results.csv"
    else:
        csv_path = ckpt_dir / f"{task}_results_{representation}.csv"
    logger.info(f"Representation: {representation} -> {csv_path}")

    # Fail fast before doing heavy I/O if the rep cannot be built
    # (e.g. the 'orb' placeholder raises NotImplementedError).
    get_rep(representation, k)

    pairs = pd.read_csv(pairs_csv)
    if len(pairs) > max_pairs:
        pairs = pairs.head(max_pairs)
    logger.info(f"Loaded {len(pairs)} pairs from {pairs_csv}")

    # Resume: skip pairs already in the checkpoint CSV
    done_pairs: set[str] = set()
    if resume and csv_path.exists():
        done_pairs = set(pd.read_csv(csv_path)["pair_id"].unique())
        logger.info(f"Resuming: {len(done_pairs)} pairs already processed")

    todo = [row.to_dict() for _, row in pairs.iterrows()
            if row["pair_id"] not in done_pairs]
    logger.info(f"{len(todo)} pairs to process with {n_jobs} workers")
    if not todo:
        return

    # Load heavy structure data once in the parent; pass as plain dicts
    # (as_dict()) so worker pickling is cheap and version-safe.
    logger.info("Loading structures ...")
    needed_rows = set()
    for p in todo:
        needed_rows.add((p["split_0"], int(p["row_idx_0"])))
        needed_rows.add((p["split_1"], int(p["row_idx_1"])))
    needed_df = pd.DataFrame(sorted(needed_rows), columns=["split", "row_idx"])
    heavy = load_selected_structures(needed_df)
    struct_dicts = {}
    for _, row in heavy.iterrows():
        struct_dicts[(row["split"], int(row["row_idx"]))] = \
            row_to_structure(row).as_dict()
    logger.info(f"Loaded {len(struct_dicts)} structures")

    t_start = time.time()
    # Smaller batches for E10 (distortion pairs can be extremely slow due
    # to AMD on large structures; SIGALRM can't interrupt C extensions).
    if task == "e10":
        batch_size = n_jobs
    else:
        batch_size = max(n_jobs * 2, 32)
    n_done = 0

    # 4-hour batch timeout — generous enough for slow AMD computations
    # that get stuck in compiled C code where SIGALRM can't interrupt.
    batch_timeout = 14400

    for bstart in range(0, len(todo), batch_size):
        batch = todo[bstart:bstart + batch_size]
        try:
            batch_results = Parallel(
                n_jobs=n_jobs, backend="loky", timeout=batch_timeout)(
                delayed(process_pair)(p, struct_dicts, task, k,
                                      per_rep_timeout, representation)
                for p in batch
            )
        except Exception as e:
            logger.error(f"  Batch at {bstart} failed: {type(e).__name__}: {e}")
            n_done += len(batch)
            continue
        batch_rows = [r for res in batch_results for r in res]
        n_done += len(batch)

        if batch_rows:
            df_new = pd.DataFrame(batch_rows)
            df_new.to_csv(csv_path, mode="a",
                          header=not csv_path.exists(), index=False)

        logger.info(f"  [{len(done_pairs) + n_done}/{len(pairs)}] "
                    f"batch done (+{len(batch_rows)} rows) | "
                    f"{time.time() - t_start:.0f}s elapsed")

    # Summary from the full checkpoint CSV (includes resumed rows)
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        logger.info("=" * 60)
        logger.info(f"Total pairs: {df['pair_id'].nunique()}")
        logger.info(f"Total rows: {len(df)}")
        mid = df[df["x"] == 0.5]
        for col in [c for c in df.columns if c.startswith("delta_")]:
            vals = mid[col].dropna()
            if len(vals) > 0:
                logger.info(f"  {col} at x=0.5: mean={vals.mean():.4f} "
                            f"median={vals.median():.4f}")
        logger.info(f"Total time: {(time.time() - t_start) / 60:.1f} min")

#!/usr/bin/env python3
"""
Generic parallel runner for the single-DOF linearity experiments
(E9' strain, E10' displacement, E11ext chemistry).

Unlike the old pair-based runner (common/runner.py), there is no
StructureMatcher / Hungarian atom mapping anywhere here: every path has
exact atom correspondence by construction (one parent structure, one
scalar path parameter). x=0 and x=1 are the two extreme structures of the
sweep, used as R(0)/R(1) for the linearity reference exactly as before, so
common.delta.compute_deltas is reused unchanged.

A "path" is one (parent structure, DOF-specific parameters) combination,
e.g. one (material, strain-mode, eps_max) triple for E9', or one
(material, direction-seed, f_max) triple for E10'. The X_VALUES grid and
δ(x) computation are identical across all three tasks.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Callable

import pandas as pd
from joblib import Parallel, delayed

from common.interpolation import time_limit  # noqa: E402
from common.delta import compute_deltas  # noqa: E402
from common.representations import get_rep  # noqa: E402

logger = logging.getLogger("single_dof_runner")

X_VALUES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

# build_fn(parent: Structure, x: float) -> Structure | None
BuildFn = Callable[[object, float], object]
# build_fn_maker(path: dict) -> BuildFn
BuildFnMaker = Callable[[dict], BuildFn]


def _row(pid: str, path: dict, x: float, t0: float, deltas: dict) -> dict:
    row = {
        "path_id": pid,
        "x": x,
        "material_id": path.get("material_id"),
        "sg": path.get("sg"),
        "n_atoms": path.get("n_atoms"),
        "time_s": time.time() - t0,
        **deltas,
    }
    for key in ("mode", "amplitude", "seed", "direction_idx", "mode_idx",
                "pettifor_distance", "scope", "primary_element",
                "n_sub_sites", "chem_class", "parent_id"):
        if key in path:
            row[key] = path[key]
    return row


def process_path(
    path: dict,
    parent_dicts: dict,
    build_fn_maker: BuildFnMaker,
    k: int,
    per_rep_timeout: int = 30,
    representation: str = "late_fusion",
    rep_kwargs: dict | None = None,
) -> list[dict]:
    """Process one single-DOF path end-to-end; one result row per x value.

    Returns [] on failure (missing parent, path-construction failure at an
    endpoint, endmember representation timeout). Individual x-values that
    time out or fail the physicality gate (build_fn returns None) are
    simply omitted.
    """
    from pymatgen.core import Structure

    pid = path["path_id"]
    t0 = time.time()
    rows: list[dict] = []
    try:
        pdict = parent_dicts.get((path["split"], int(path["row_idx"])))
        if pdict is None:
            logger.warning(f"  {pid}: missing parent structure")
            return rows
        parent = Structure.from_dict(pdict)

        build_fn = build_fn_maker(path)
        rep = get_rep(representation, k, **(rep_kwargs or {}))

        s_end0 = build_fn(parent, 0.0)
        s_end1 = build_fn(parent, 1.0)
        if s_end0 is None or s_end1 is None:
            logger.warning(f"  {pid}: endpoint construction failed")
            return rows

        rep.prepare_path(s_end0, s_end1)

        if getattr(rep, "supports_batch", False):
            x_list, s_x_list = [], []
            for x in X_VALUES:
                s_x = build_fn(parent, x)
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
                rows.append(_row(pid, path, x, t0,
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
            s_x = build_fn(parent, x)
            if s_x is None:
                continue
            try:
                with time_limit(per_rep_timeout):
                    blocks_x = rep.blocks(s_x)
            except (TimeoutError, Exception) as e:
                logger.debug(f"  {pid}: x={x} skipped: {type(e).__name__}: {e}")
                continue
            rows.append(_row(pid, path, x, t0,
                             compute_deltas(blocks_x, blocks_0, blocks_1, x)))
    except Exception as e:
        logger.error(f"  {pid}: failed: {type(e).__name__}: {e}")
    return rows


def run_single_dof_experiment(
    task: str,
    paths_csv: str,
    ckpt_dir: str,
    build_fn_maker: BuildFnMaker,
    k: int,
    max_paths: int,
    resume: bool,
    n_jobs: int,
    per_rep_timeout: int = 30,
    representation: str = "late_fusion",
    rep_kwargs: dict | None = None,
    output_suffix: str | None = None,
) -> None:
    """Load paths + parent structures, process in parallel with batch
    checkpointing. ``build_fn_maker`` is task-specific (see
    task_e9_strain/, task_e10_displacement/, task_e11ext_chemistry/).
    """
    from common.data_loading import load_selected_structures, row_to_structure

    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if representation == "late_fusion":
        csv_path = ckpt_dir / f"{task}_results{output_suffix or ''}.csv"
    else:
        csv_path = ckpt_dir / f"{task}_results_{representation}{output_suffix or ''}.csv"
    logger.info(f"Representation: {representation} -> {csv_path}")

    get_rep(representation, k)  # fail fast if the rep can't be built

    paths = pd.read_csv(paths_csv)
    if len(paths) > max_paths:
        paths = paths.head(max_paths)
    logger.info(f"Loaded {len(paths)} paths from {paths_csv}")

    done_paths: set[str] = set()
    if resume and csv_path.exists():
        done_paths = set(pd.read_csv(csv_path)["path_id"].unique())
        logger.info(f"Resuming: {len(done_paths)} paths already processed")

    todo = [row.to_dict() for _, row in paths.iterrows()
            if row["path_id"] not in done_paths]
    logger.info(f"{len(todo)} paths to process with {n_jobs} workers")
    if not todo:
        return

    logger.info("Loading parent structures ...")
    needed_rows = {(p["split"], int(p["row_idx"])) for p in todo}
    needed_df = pd.DataFrame(sorted(needed_rows), columns=["split", "row_idx"])
    heavy = load_selected_structures(needed_df)
    parent_dicts = {}
    for _, row in heavy.iterrows():
        parent_dicts[(row["split"], int(row["row_idx"]))] = \
            row_to_structure(row).as_dict()
    logger.info(f"Loaded {len(parent_dicts)} parent structures")

    t_start = time.time()
    batch_size = max(n_jobs * 2, 32)
    n_done = 0
    batch_timeout = 14400

    for bstart in range(0, len(todo), batch_size):
        batch = todo[bstart:bstart + batch_size]
        try:
            batch_results = Parallel(
                n_jobs=n_jobs, backend="loky", timeout=batch_timeout)(
                delayed(process_path)(p, parent_dicts, build_fn_maker, k,
                                      per_rep_timeout, representation,
                                      rep_kwargs)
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

        logger.info(f"  [{len(done_paths) + n_done}/{len(paths)}] "
                    f"batch done (+{len(batch_rows)} rows) | "
                    f"{time.time() - t_start:.0f}s elapsed")

    if csv_path.exists():
        df = pd.read_csv(csv_path)
        logger.info("=" * 60)
        logger.info(f"Total paths: {df['path_id'].nunique()}")
        logger.info(f"Total rows: {len(df)}")
        mid = df[df["x"] == 0.5]
        for col in [c for c in df.columns if c.startswith("delta_")]:
            vals = mid[col].dropna()
            if len(vals) > 0:
                logger.info(f"  {col} at x=0.5: mean={vals.mean():.4f} "
                            f"median={vals.median():.4f}")
        logger.info(f"Total time: {(time.time() - t_start) / 60:.1f} min")

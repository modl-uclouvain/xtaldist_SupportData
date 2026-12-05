#!/usr/bin/env python3
"""
Merge summary_metrics_10k.csv (and wilcoxon_pairs.csv, if present) from
several split sweep runs (each in its own --output-subdir, see
run_jarvis_eval_10k.sh --step sweep --output-subdir ...) into a single
combined file under the parent subsample directory.

Usage:
    python merge_sweep_results.py --subsample-dir results \
        --subdirs sweep_A_latefusion sweep_B_early sweep_C_cross sweep_D_baselines
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Merge split sweep outputs into one summary")
    parser.add_argument("--subsample-dir", type=Path, required=True)
    parser.add_argument("--subdirs", type=str, nargs="+", required=True)
    parser.add_argument("--output-name", type=str, default="summary_metrics_10k.csv")
    args = parser.parse_args()

    summary_frames = []
    wilcoxon_frames = []
    for sub in args.subdirs:
        d = args.subsample_dir / sub
        summary_path = d / "summary_metrics_10k.csv"
        wilcoxon_path = d / "wilcoxon_pairs.csv"
        if summary_path.exists():
            df = pd.read_csv(summary_path)
            df["source_subdir"] = sub
            summary_frames.append(df)
            logger.info(f"{sub}: {len(df)} summary rows")
        else:
            logger.warning(f"{sub}: no summary_metrics_10k.csv found at {summary_path}")
        if wilcoxon_path.exists():
            wdf = pd.read_csv(wilcoxon_path)
            wdf["source_subdir"] = sub
            wilcoxon_frames.append(wdf)
            logger.info(f"{sub}: {len(wdf)} wilcoxon rows")

    if not summary_frames:
        raise SystemExit("No summary_metrics_10k.csv files found in any subdir.")

    merged = pd.concat(summary_frames, ignore_index=True)
    dupe_metrics = merged.duplicated(subset=["metric", "property", "k"]).sum()
    if dupe_metrics:
        logger.warning(f"{dupe_metrics} duplicate (metric, property, k) rows across subdirs -- "
                        f"check for overlapping --fusion-modes between split jobs.")

    out_path = args.subsample_dir / args.output_name
    merged.to_csv(out_path, index=False)
    logger.info(f"Wrote merged summary ({len(merged)} rows) to {out_path}")

    if wilcoxon_frames:
        merged_w = pd.concat(wilcoxon_frames, ignore_index=True)
        w_out_path = args.subsample_dir / "wilcoxon_pairs.csv"
        merged_w.to_csv(w_out_path, index=False)
        logger.info(f"Wrote merged wilcoxon ({len(merged_w)} rows) to {w_out_path}")
    else:
        logger.warning("No wilcoxon_pairs.csv found in any subdir -- since AAMD configs and "
                        "baselines were split across separate jobs, no job had both in its "
                        "residual_store simultaneously. Run a small follow-up job with the "
                        "winning AAMD config + all baselines together (same --output-dir) to "
                        "get real Wilcoxon comparisons, per E6_PROGRESS.md note.")


if __name__ == "__main__":
    main()

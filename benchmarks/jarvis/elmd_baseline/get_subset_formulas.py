#!/usr/bin/env python3
"""Extract formula compositions for the locked 10K JARVIS-DFT subset.

Usage:
    python get_subset_formulas.py [--jids-json FILE] [--jarvis-csv FILE] [--output CSV]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

_HERE = Path(__file__).resolve().parent
_DEFAULT_JIDS = _HERE / "Jarvis_dataset"
_DEFAULT_JARVIS_CSV = Path("jarvis_dft_3d_with_structures.csv")
_DEFAULT_OUTPUT = _HERE / "subset_compositions.csv"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jids-json", type=Path, default=_DEFAULT_JIDS,
                   help="JSON file with the locked 10K JID list")
    p.add_argument("--jarvis-csv", type=Path, default=_DEFAULT_JARVIS_CSV,
                   help="Full JARVIS DFT CSV with jid and formula columns")
    p.add_argument("--output", type=Path, default=_DEFAULT_OUTPUT)
    args = p.parse_args()

    with args.jids_json.open() as f:
        locked_jids = json.load(f)

    if isinstance(locked_jids, dict):
        for key in ("jids", "jid", "ids"):
            if key in locked_jids:
                locked_jids = locked_jids[key]
                break
        else:
            raise ValueError("JSON contains a dictionary, but no JID list was found")

    locked_jids = [str(jid) for jid in locked_jids]
    jid_set = set(locked_jids)

    df = pd.read_csv(args.jarvis_csv, low_memory=False)

    required = {"jid", "formula"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df["jid"] = df["jid"].astype(str)
    subset = df[df["jid"].isin(jid_set)][["jid", "formula"]].copy()

    order = {jid: i for i, jid in enumerate(locked_jids)}
    subset["_order"] = subset["jid"].map(order)
    subset = subset.sort_values("_order").drop(columns="_order")

    if subset["jid"].duplicated().any():
        raise ValueError("The source CSV contains duplicate JIDs")

    missing_jids = [jid for jid in locked_jids if jid not in set(subset["jid"])]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    subset.to_csv(args.output, index=False)

    print(f"Wrote: {args.output}")
    print(f"Locked JIDs: {len(locked_jids)}")
    print(f"Matched rows: {len(subset)}")
    print(f"Missing JIDs: {len(missing_jids)}")
    if missing_jids:
        print("First missing JIDs:", missing_jids[:20])


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Compute cluster purity, global silhouette, and intra/inter distance ratio
for the a0- and Lc-normalised MP-20 distance matrices.

Usage:
    python compute_metrics.py [--results-dir DIR] [--cohort-dir DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from xtaldist.evaluation import local_metrics

_HERE = Path(__file__).resolve().parent
_DEFAULT_RESULTS = _HERE / "results"
_DEFAULT_COHORT = _HERE.parent / "task1_mp20_cohort"
K_VALUES = [10, 20, 50]
LABEL_COLUMN = "spacegroup_number"


def load_metadata(cohort_dir: Path):
    metadata = pd.read_csv(cohort_dir / "mp20_amd_embeddings_top15_sg.csv").reset_index(drop=True)
    if LABEL_COLUMN not in metadata.columns:
        raise ValueError(f"Metadata missing '{LABEL_COLUMN}'")
    spg = pd.to_numeric(metadata[LABEL_COLUMN], errors="raise").to_numpy()
    return spg


def load_distance_matrix(path: Path, name: str, n: int):
    D = np.load(path)
    if D.ndim != 2 or D.shape != (n, n):
        raise ValueError(f"{name} matrix shape {D.shape}, expected ({n},{n})")
    if not np.all(np.isfinite(D)):
        raise ValueError(f"{name} matrix contains NaN/inf")
    if not np.allclose(D, D.T, atol=1e-8):
        raise ValueError(f"{name} matrix not symmetric")
    if not np.allclose(np.diag(D), 0.0, atol=1e-8):
        raise ValueError(f"{name} matrix diagonal not zero")
    return D.astype(np.float64, copy=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", type=Path, default=_DEFAULT_RESULTS)
    p.add_argument("--cohort-dir", type=Path, default=_DEFAULT_COHORT)
    args = p.parse_args()

    spg = load_metadata(args.cohort_dir)
    n = len(spg)
    print(f"[INFO] {n} structures, {np.unique(spg).size} space groups")

    D_a0 = load_distance_matrix(args.results_dir / "mp20_E3_D_a0.npy", "a0", n)
    D_Lc = load_distance_matrix(args.results_dir / "mp20_E3_D_Lc.npy", "Lc", n)

    purity_rows = []
    for norm_name, D in [("a0", D_a0), ("Lc", D_Lc)]:
        for k in K_VALUES:
            purity = float(local_metrics.cluster_purity(D.copy(), spg, k=k))
            purity_rows.append({"normalisation": norm_name, "k": k, "purity": purity})
            print(f"[INFO] {norm_name} k={k} purity={purity:.8f}")

    silhouette_rows = []
    for norm_name, D in [("a0", D_a0), ("Lc", D_Lc)]:
        score = float(local_metrics.global_silhouette_score(D.copy(), spg))
        silhouette_rows.append({"normalisation": norm_name, "silhouette": score})
        print(f"[INFO] {norm_name} silhouette={score:.8f}")

    ratio_rows = []
    for norm_name, D in [("a0", D_a0), ("Lc", D_Lc)]:
        ratio = float(local_metrics.intra_inter_distance_ratio(D.copy(), spg))
        ratio_rows.append({"normalisation": norm_name, "intra_inter_ratio": ratio})
        print(f"[INFO] {norm_name} intra_inter_ratio={ratio:.8f}")

    pd.DataFrame(purity_rows).to_csv(args.results_dir / "a6_cluster_purity.csv", index=False)
    pd.DataFrame(silhouette_rows).to_csv(args.results_dir / "a7_global_silhouette.csv", index=False)
    pd.DataFrame(ratio_rows).to_csv(args.results_dir / "a8_intra_inter_ratio.csv", index=False)
    print(f"[DONE] Saved 3 metric CSVs to {args.results_dir}")


if __name__ == "__main__":
    main()

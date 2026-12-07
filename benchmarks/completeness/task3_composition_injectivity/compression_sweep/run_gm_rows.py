#!/usr/bin/env python3
"""E5 task 3c rows for the learned element spaces (DESIGN_element_spaces.md, T5).

Composition block c = counts @ E and NNLS recovery of the counts, as run_compression_sweep.py, for
  gm_net  (GM structural_network U, as delivered) at 4, 8, 12
  gm_comp (GM composition-route Z, as delivered)  at 4, 8, 12
  mattervial and substitution, PCA and NMF        at 4, 8, 12
on the same 100,000 synthetic and 100,000 real formulas. Every matrix is restricted to the 80
elements of ELEMENT_LIST (Z = 1-86) that have a vector in all embeddings (He, Ne, Ar, Po, At, Rn
removed), so NNLS sees the same candidate set for every embedding; formulas containing a removed
element are dropped and counted (none are expected). Restricting the columns is equivalent to
zeroing the removed rows, because the dropped formulas are the only ones with non-zero counts there.

One CSV row per grid point, appended after each point; points already in the CSV are skipped.

Usage
  python run_gm_rows.py --synthetic-path .../synthetic_formulas.npz --real-path .../real_compositions.npz \
      --out ../../results/task3c_gm_rows.csv --n-jobs 32 [--limit 1000]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
import run_compression_sweep as rcs  # noqa: E402  (also puts xtaldist-dev/src and benchmarks/ on sys.path)
from common.data_loading import ELEMENT_LIST  # noqa: E402
from xtaldist.embeddings import Embedding, load_embeddings  # noqa: E402

EXCLUDED = ("He", "Ne", "Ar", "Po", "At", "Rn")
DIMS = (4, 8, 12)
DEFAULT_E5 = Path("/path/to/xtaldist_workspace/xtaldist_development/xtaldist_experiments/"
                  "E5_completeness/task3_composition_injectivity/results")


def grid():
    out = []
    for d in DIMS:
        out.append(("gm_net", "native", d))
        out.append(("gm_comp", "native", d))
    for emb in ("mattervial", "substitution"):
        for method in ("pca", "nmf"):
            for d in DIMS:
                out.append((emb, method, d))
    return out


def load(emb, method, dim):
    if emb.startswith("gm_"):
        return load_embeddings(Embedding.GM_ELEMENT_SPACE, route=emb[3:], dim=dim)
    return rcs.load_for_grid(emb, method, dim)[0]


def n_collisions(counts, E):
    """Distinct count vectors whose descriptors coincide (to 1e-9) with another distinct one."""
    U = np.unique(counts, axis=0)
    D = np.round(U @ E, 9)
    return int(len(U) - len(np.unique(D, axis=0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic-path", type=Path, default=DEFAULT_E5 / "synthetic_formulas.npz")
    ap.add_argument("--real-path", type=Path, default=DEFAULT_E5 / "real_compositions.npz")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="first N formulas of each source (debug)")
    args = ap.parse_args()

    keep = np.array([e not in EXCLUDED for e in ELEMENT_LIST])
    cand = [e for e in ELEMENT_LIST if e not in EXCLUDED]
    syn = np.load(args.synthetic_path, allow_pickle=True)
    real = np.load(args.real_path, allow_pickle=True)
    sources = {"synthetic": (syn["count_vectors"][:args.limit], syn["formula_type"][:args.limit]),
               "real": (real["count_vectors"][:args.limit], None)}
    data = {}
    for name, (C, ft) in sources.items():
        good = C[:, ~keep].sum(1) == 0
        data[name] = (C[good][:, keep].astype(np.float64), None if ft is None else ft[good],
                      int((~good).sum()))
        print(f"{name}: {len(C)} formulas, {int((~good).sum())} dropped (contain {EXCLUDED})", flush=True)

    done = set()
    if args.out.exists():
        old = pd.read_csv(args.out)
        done = set(zip(old["embedding"], old["method"], old["dim"].astype(int), old["formula_source"]))
    for emb, method, dim in grid():
        E_full = rcs.build_embedding_matrix(load(emb, method, dim))
        missing = [e for e, row in zip(ELEMENT_LIST, E_full) if e in cand and not row.any()]
        if missing:
            raise SystemExit(f"{emb}/{method}{dim}: no vector for candidate elements {missing}")
        E = E_full[keep]
        for src, (C, ft, n_drop) in data.items():
            if (emb, method, dim, src) in done:
                continue
            t0 = time.time()
            desc = C @ E
            rec = rcs.recover_counts_nnls(desc, E, n_jobs=args.n_jobs)
            row = {"embedding": emb, "method": method, "dim": dim, "actual_dim": E.shape[1],
                   "formula_source": src, "n_formulas": len(C), "n_dropped_excluded_elements": n_drop,
                   "n_candidates": int(keep.sum()), "candidates": " ".join(cand),
                   **rcs.compute_metrics(C, rec, desc),
                   "n_descriptor_collisions": n_collisions(C, E)}
            err = np.abs(C - rec).max(1)
            n_el = (C > 0).sum(1)
            row["exact_rate_by_n_elements"] = json.dumps(
                {int(k): float((err[n_el == k] < 0.5).mean()) for k in np.unique(n_el)})
            if ft is not None:
                for t in ("binary", "ternary", "quaternary"):
                    m = ft == t
                    if m.any():
                        row[f"{t}_exact_rate"] = float((err[m] < 0.5).mean())
                        row[f"{t}_mean_err"] = float(err[m].mean())
            row["time_s"] = time.time() - t0
            df = pd.DataFrame([row])
            args.out.parent.mkdir(parents=True, exist_ok=True)
            if args.out.exists():
                df = pd.concat([pd.read_csv(args.out), df], ignore_index=True)
            df.to_csv(args.out, index=False)
            print(f"{emb}/{method}{dim}/{src}: exact {row['exact_recovery_rate']:.4f} "
                  f"mean max err {row['mean_max_abs_error']:.3f} min sep {row['min_separation']:.4g} "
                  f"collisions {row['n_descriptor_collisions']} ({row['time_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

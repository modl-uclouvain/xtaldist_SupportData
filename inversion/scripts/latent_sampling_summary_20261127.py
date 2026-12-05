"""Numbers for the paper's paragraph on sampling new vectors in R_ext (final decoder, 2026-11-27), into one JSON.

Samplers (xtaldist_inv/latent/l3/<s>/): gauss (PPCA in (N, SG) groups), local (convex mix of a training vector and
one of its 5 nearest neighbours), flow (flow-matching generator over R_ext conditioned on N,
latent/flow/r_flow.py). Per sampler and decoder configuration (search, retrieval): l3_summary_final_<cfg>.json and
l3_analysis_final_<cfg>.csv written by latent/l3_analyse.py; decoder-independent quantities from l3_rows.csv
(lattice residual of the sampled lattice block; distance to the nearest training vector) and, for the generator,
flow_diagnostics.json (real test vectors as reference).
Run outputs are read from $XTALDIST_INV (default inversion/results/raw, which holds the inputs listed above).
Usage (orb_env): python scripts/latent_sampling_summary_20261127.py results/20261127/latent_sampling_summary.json
660-vector sets (2026-11-28; 60 per N for samplers and generator, generator at temperature 0.4):
  python scripts/latent_sampling_summary_20261127.py results/20261127/latent_sampling_summary_660.json gauss660 local660 flow_t0.4
Per-vector rate: new, unique, valid, ordered and within 0.1 eV/atom of the hull, over all sampled vectors.
Bootstrap (2026-11-28): 95% percentile intervals of the per-vector rate (10,000 resamples of the sampled vectors,
seed 0) and of the ratios between sets ("ratios": each set resampled independently).
A set name "A+B" pools independent samples (the two sampling seeds of the generator): rows are concatenated, counts
are summed, uniqueness stays within each sample, and medians are recomputed on the pooled rows.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
INV = Path(os.environ.get("XTALDIST_INV", HERE / "results" / "raw"))  # run outputs; default: copy in the repo
L3 = INV / "latent" / "l3"


B, RNG = 10000, np.random.default_rng(0)


def boot_rate(x):
    """Bootstrap replicates of the mean of indicator array x (resampling its entries)."""
    return x[RNG.integers(0, len(x), (B, len(x)))].mean(1)


def main():
    out, ind = {}, {}
    for s in (sys.argv[2:] or ("gauss", "local", "flow")):
        parts = s.split("+")
        meta = pd.concat([pd.read_csv(L3 / p / "l3_rows.csv") for p in parts], ignore_index=True)
        o = {"samples": len(meta), "no_cell": int(meta["lat_residual"].isna().sum()),
             "lat_residual_median": float(meta["lat_residual"].median()),
             "d_nn_ratio_median": float((meta["d_nn"] / meta["d_nn_train"]).median())}
        for cfg in ("search", "retr"):
            fs = [L3 / p / f"l3_summary_final_{cfg}.json" for p in parts]
            if not all(f.exists() for f in fs):
                continue
            js = [json.loads(f.read_text()) for f in fs]
            summ = js[0] if len(js) == 1 else {k: sum(j[k] for j in js) for k, v in js[0].items() if isinstance(v, int)}
            a = pd.concat([pd.read_csv(L3 / p / f"l3_analysis_final_{cfg}.csv") for p in parts], ignore_index=True)
            d = a[a["decoded"].astype(bool)]
            nb = lambda c: d[c].fillna(False).astype(bool)
            nuv = nb("novel") & nb("unique") & nb("valid")
            summ["novel_unique_valid_ordered"] = int((nuv & nb("ordered")).sum())
            summ["nuv_ehull_below_0.1"] = int((nuv & (d["ehull_relaxed"] < 0.1)).sum()) if "ehull_relaxed" in d else None
            summ["nuv_ehull_median"] = float(d.loc[nuv, "ehull_relaxed"].median()) if "ehull_relaxed" in d else None
            summ["nuv_ordered_ehull_below_0.1"] = int((nuv & nb("ordered") & (d["ehull_relaxed"] < 0.1)).sum())
            summ["per_vector_nuv_ordered_ehull_below_0.1"] = summ["nuv_ordered_ehull_below_0.1"] / len(a)
            hit = np.zeros(len(a), bool)  # per sampled vector: new, unique, valid, ordered, within 0.1 eV/atom
            hit[d.index[(nuv & nb("ordered") & (d["ehull_relaxed"] < 0.1)).to_numpy()]] = True
            ind[(s, cfg)] = rep_ = boot_rate(hit.astype(float))
            summ["per_vector_ci95"] = [float(np.percentile(rep_, 2.5)), float(np.percentile(rep_, 97.5))]
            summ["returns_training_structure"] = int((~nb("novel")).sum())
            summ["by_N_decoded"] = {int(n): [int(g["decoded"].astype(bool).sum()), len(g)] for n, g in a.groupby("N")}
            o[cfg] = summ
        if s.startswith("flow") and len(parts) == 1:
            o["diagnostics"] = json.loads((L3 / s / "flow_diagnostics.json").read_text())
        out[s] = o
    flows = [s for s in out if s.startswith("flow")]
    out["ratios"] = {}
    for cfg in ("search", "retr"):
        for f in flows:
            for ref in ("local660", "gauss660"):
                if (f, cfg) in ind and (ref, cfg) in ind:
                    r = ind[(f, cfg)] / ind[(ref, cfg)]
                    out["ratios"][f"{f}/{ref}/{cfg}"] = {
                        "ratio": out[f][cfg]["per_vector_nuv_ordered_ehull_below_0.1"]
                        / out[ref][cfg]["per_vector_nuv_ordered_ehull_below_0.1"],
                        "ci95": [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]}
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out["ratios"], indent=1))
    for s, o in out.items():
        if s == "ratios":
            continue
        print(s, {k: v for k, v in o.items() if not isinstance(v, dict)})
        for cfg in ("search", "retr"):
            if cfg in o:
                print("  ", cfg, {k: o[cfg].get(k) for k in ("decoded", "valid", "novel", "unique", "novel_unique_valid",
                                                              "nuv_ehull_below_0.1", "nuv_ehull_median",
                                                              "returns_training_structure", "ehull_relaxed_median",
                                                              "nuv_ordered_ehull_below_0.1", "per_vector_nuv_ordered_ehull_below_0.1",
                                                              "per_vector_ci95")})


if __name__ == "__main__":
    main()

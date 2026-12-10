"""Novelty, uniqueness and stable fraction among the decoded, valid and ordered samples (v6 generation paragraph).

generator_comparison.json stores the funnel over all samples and the hit rate conditional on valid and ordered
decodes, but not these three fractions within that subset (its funnel stages use different denominators, e.g.
ehull_below_0.1 counts every row with a hull energy). This script computes them from the per-structure frames with
the masks of generator_comparison_summary_20261201.py (its ours() and generator() functions are imported):
  subset      decoded & valid & ordered (for the published generators every evaluated sample is decoded)
  novelty     novel against the union of the Alex-MP-20 and MP-20 training splits (novel & novel_mp20)
  uniqueness  unique
  stable      ehull_relaxed < 0.1 eV/atom; a sample without a hull energy counts as not stable, as in the hit
              definition (hull_undefined gives their number)
Rows: flow model (pooled flow_t0.4 + flow_t0.4_s1), search and retrieval decoders; MatterGen trained on Alex-MP-20
(mattergen_alex), the comparison printed next to it.

Inputs (relative to $XTALDIST_INV): latent/l3/<set>/l3_analysis_final_<cfg>.csv, latent/l3/gen/ours/<set>_<cfg>.csv,
latent/l3/gen/mattergen_alex/{g1_analysis.csv,counts.json}.
Usage (orb_env, CPU): XTALDIST_INV=<run dir> python scripts/generator_conditional_breakdown_20261207.py \
          results/20261201/generator_conditional_breakdown.json
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generator_comparison_summary_20261201 as G  # noqa: E402


def breakdown(a_frame_masks):
    vo, nov, uq, eh = a_frame_masks
    n = int(vo.sum())
    return {"subset": "decoded, valid and ordered samples", "n": n, "hull_undefined": int(np.isnan(eh[vo]).sum()),
            "novel_union": int(nov[vo].sum()), "unique": int(uq[vo].sum()), "stable": int((eh[vo] < 0.1).sum()),
            "novelty_union_frac": float(nov[vo].mean()), "uniqueness_frac": float(uq[vo].mean()),
            "stable_frac": float((eh[vo] < 0.1).mean())}


def frames_ours(cfg):
    import pandas as pd
    parts = []
    for s in G.OURS:
        a = pd.read_csv(G.INV / "latent" / "l3" / s / f"l3_analysis_final_{cfg}.csv")
        u = pd.read_csv(G.INV / "latent" / "l3" / "gen" / "ours" / f"{s}_{cfg}.csv")
        parts.append(a.merge(u, on="row", how="left", validate="1:1"))
    a = pd.concat(parts, ignore_index=True)
    vo = G.b(a, "decoded") & G.b(a, "valid") & G.b(a, "ordered")
    return a, vo


def main():
    out = Path(sys.argv[1])
    if out.exists():
        raise FileExistsError(out)
    # 2026-12-10: GC_REGISTERED overrides the registered latent-sampling summary (lattice-recovery rerun)
    reg = json.loads(Path(os.environ.get("GC_REGISTERED", G.REPO / "inversion/results/20261127/latent_sampling_summary_660.json")).read_text())
    res = {}
    for name, cfg in (("flow_search", "search"), ("flow_retr", "retr")):
        a, vo = frames_ours(cfg)
        _, ind, _, vo_ref = G.ours(G.INV / "latent" / "l3", G.INV / "latent" / "l3" / "gen", cfg, reg)
        assert (vo == vo_ref).all()  # same subset as the conditional rate of generator_comparison.json
        nov = G.b(a, "novel") & G.b(a, "novel_mp20")
        o = breakdown((vo, nov, G.b(a, "unique"), a["ehull_relaxed"].to_numpy(float)))
        o["hits_union"] = int(ind["union"].sum())
        o["rate_union"] = float(ind["union"][vo].mean())  # = generator_comparison.json conditional.rate_union
        res[name] = o
    import pandas as pd
    gd = G.INV / "latent" / "l3" / "gen" / "mattergen_alex"
    df = pd.read_csv(gd / "g1_analysis.csv")
    # test=True only skips the >= 5000 stored-set check of the MP-20 generators (4113 stored samples here; the size
    # of this set is checked by generator_ext_summary_20261204.py)
    _, ind, _, vo = G.generator(gd, "mattergen_alex", True)
    nov = G.b(df, "novel") & G.b(df, "novel_mp20")
    o = breakdown((vo, nov, G.b(df, "unique"), df["ehull_relaxed"].to_numpy(float)))
    o["samples"] = len(df)
    res["ext_mattergen_alex"] = o
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    for k, v in res.items():
        print(f"{k:20s} n={v['n']:5d} novelty {100 * v['novelty_union_frac']:.1f} uniqueness "
              f"{100 * v['uniqueness_frac']:.1f} stable {100 * v['stable_frac']:.1f}")


if __name__ == "__main__":
    main()

"""Additional published-generator rows for Table 5 (2026-12-04): external sample sets scored by
latent/g1_generators.py (extprep, relax2, build, score, unique, merge) and added to an existing
generator_comparison.json as new keys only.

Sets (latent/l3/gen/<g>/g1_analysis.csv):
  chemeleon2_mp20       Chemeleon2 with RL, MP-20 (released samples, github.com/hspark1212/chemeleon2)
  chemeleon2_alex       Chemeleon2 with RL, Alex-MP-20 (released samples)
  mattergen_alex        MatterGen mattergen_base (Alex-MP-20), our samples of the public checkpoint
  mattergen_mp20_ours   MatterGen mp_20_base (MP-20), our samples; control against the xtalmet MatterGen row
Row construction and rates as generator_comparison_summary_20261201.generator / rates (same indicators and
bootstrap size). "own" is the model's own training split: MP-20 train for the MP-20 models, Alex-MP-20 train for
the Alex-MP-20 models. The existing keys are not recomputed: the new rows use their own bootstrap stream
(default_rng(1), draw order in meta_ext_20261204), so every value already in the file is unchanged.
Usage: python inversion/scripts/generator_ext_summary_20261204.py results/20261201/generator_comparison.json \
           --sets chemeleon2_mp20 chemeleon2_alex [mattergen_alex mattergen_mp20_ours]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import generator_comparison_summary_20261201 as G  # noqa: E402

TRAINING = {"chemeleon2_mp20": "MP-20", "chemeleon2_alex": "Alex-MP-20", "mattergen_alex": "Alex-MP-20",
            "mattergen_mp20_ours": "MP-20"}
NOTE = {"chemeleon2_mp20": "Chemeleon2 with RL (novelty and MACE e_hull rewards), released samples",
        "chemeleon2_alex": "Chemeleon2 with RL (novelty and MACE e_hull rewards), released samples",
        "mattergen_alex": "MatterGen mattergen_base, our samples (seeds 1000-1009, data/mattergen_samples)",
        "mattergen_mp20_ours": "MatterGen mp_20_base, our samples; control for the xtalmet MatterGen row"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--sets", nargs="+", required=True, choices=list(TRAINING))
    ap.add_argument("--gen-dir", type=Path, default=G.INV / "latent" / "l3" / "gen")
    a = ap.parse_args()
    res = json.loads(a.out.read_text())
    G.RNG = np.random.default_rng(1)
    order = []
    for g in a.sets:
        key = f"ext_{g}"
        assert key not in res, f"{key} already in {a.out}"
        info = json.loads((a.gen_dir / g / "complement.json").read_text())  # extprep: 5,000 drawn, 2-12 kept
        assert info["selected"] == 5000, (g, info["selected"])
        # test=True only skips generator()'s stored_set >= 5000 check, which counts rows before the 2-12 filter for
        # the xtalmet sets; for external sets build sees the kept rows only (the 5,000 draw is checked above)
        o, ind, N, vo = G.generator(a.gen_dir / g, g, True)
        o["n_stored_set"] = info["selected"]
        if TRAINING[g] == "Alex-MP-20":  # own training split is Alex-MP-20 train: own = alex
            ind = dict(ind, own=ind["alex"])
            f = o["funnel"]
            f["novel_own"], f["hits_own"] = f["novel_alex"], f["hits_alex"]
            o["new_own_frac"] = o["new_alex_frac"]
            o["own_reference"] = "Alex-MP-20 train"
        o["training"], o["note"] = TRAINING[g], NOTE[g]
        raw, st = G.draw(g, ind, N, order)
        o.update(G.rates(ind, N, raw, st))
        o["by_N"] = G.by_n(ind, N)
        o["conditional"] = G.conditional(ind, vo, g, order)
        res[key] = o
        print(f"{g:22s} n {o['n_samples']} union {100 * o['rate_union']:.1f} "
              f"[{100 * o['rate_union_ci'][0]:.1f}, {100 * o['rate_union_ci'][1]:.1f}] own {100 * o['rate_own']:.1f}",
              flush=True)
    res.setdefault("meta_ext_20261204", {})
    res["meta_ext_20261204"].update({g: {"script": "inversion/scripts/generator_ext_summary_20261204.py",
                                         "bootstrap": {"B": G.B, "seed": 1}} for g in a.sets})
    res["meta_ext_20261204"].setdefault("order", []).extend(order)
    a.out.write_text(json.dumps(res, indent=1))
    print("added", [f"ext_{g}" for g in a.sets], "->", a.out)


if __name__ == "__main__":
    main()

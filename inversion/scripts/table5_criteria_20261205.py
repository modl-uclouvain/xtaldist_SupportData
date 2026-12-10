"""Table 5 criteria, every row: each criterion as a percentage of all samples and of the samples decoded to a valid,
ordered structure (VO). Frames as in generator_comparison_summary_20261201.ours (our Alex-MP-20 variants),
mp20_score._frame (our MP-20 rows, MP-20 decoder A, search) and g1_analysis.csv (published rows). Checks that the
all-sample S.U.N. rate equals the stored one in generator_comparison.json. Writes results/20261201/table5_criteria.json
and prints a markdown table. Usage (from xtaldist-dev/inversion): python scripts/table5_criteria_20261205.py"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import generator_comparison_summary_20261201 as G  # noqa: E402

RAW = G.INV
GEN, L3, MP = RAW / "latent" / "l3" / "gen", RAW / "latent" / "l3", RAW / "latent" / "l3" / "gen_mp20"
# 2026-12-10: T5_DIR overrides the results folder read (generator_comparison.json) and written (lattice-recovery rerun)
T5_DIR = Path(os.environ["T5_DIR"]) if os.environ.get("T5_DIR") else HERE.parent / "results" / "20261201"
res = json.load(open(T5_DIR / "generator_comparison.json"))
b = G.b


def ours_frame(kind, cfg="search"):
    parts = []
    for s in ("flow_t0.4", "flow_t0.4_s1"):
        if kind in ("hard", "ss"):
            a = pd.read_csv(GEN / kind / "residual" / f"{s}_{cfg}.csv")
        else:
            dec = "final" if kind == "raw" else "pure"
            a = pd.read_csv(L3 / s / f"l3_analysis_{dec}_{cfg}.csv")
            u = pd.read_csv(GEN / "ours" / (f"{s}_{cfg}.csv" if dec == "final" else f"{s}_{dec}_{cfg}.csv"))
            a = a.merge(u, on="row", how="left", validate="1:1")
        parts.append(a)
    return pd.concat(parts, ignore_index=True)


def mp20_frame(t, suf):
    parts = []
    for s in (f"flow_mp20_t{t}", f"flow_mp20_t{t}_s1"):
        v = f"A{suf}_search"
        a = pd.read_csv(L3 / s / f"l3_analysis_final_{v}.csv")
        a = a.merge(pd.read_csv(MP / "ours" / f"{s}_{v}.csv"), on="row", how="left", validate="1:1")
        parts.append(a)
    return pd.concat(parts, ignore_index=True)


def crit(a, own, decoded_col=True):
    dec = b(a, "decoded") if decoded_col else np.ones(len(a), bool)
    eh = a["ehull_relaxed"].to_numpy(float)
    vo = dec & b(a, "valid") & b(a, "ordered")
    m = {"decoded": dec, "valid_ordered": vo, "unique": dec & b(a, "unique"),
         "novel_own": dec & b(a, own), "novel_union": dec & b(a, "novel") & b(a, "novel_mp20"),
         "stable": dec & (eh < 0.1)}
    m["sun"] = vo & (eh < 0.1) & b(a, "unique") & b(a, "novel") & b(a, "novel_mp20")
    n, nvo = len(a), int(vo.sum())
    return {"n": n, "n_vo": nvo, "all": {k: 100 * v.sum() / n for k, v in m.items()},
            "vo": {k: 100 * (v & vo).sum() / nvo for k, v in m.items() if k not in ("decoded", "valid_ordered")}}


rows = []
for name, key, a, own in (
        ("Ours Alex-MP-20, raw", ("flow_search",), ours_frame("raw"), "novel"),
        ("Ours Alex-MP-20, one species/site", ("flow_search", "pure"), ours_frame("pure"), "novel"),
        ("Ours Alex-MP-20, hardened", ("flow_search", "hardened", "residual"), ours_frame("hard"), "novel"),
        ("Ours Alex-MP-20, solid solution", ("flow_search", "solid_solution", "residual"), ours_frame("ss"), "novel"),
        ("Ours MP-20 T0.4, raw", ("flow_mp20_A_search",), mp20_frame("0.4", ""), "novel_mp20"),
        ("Ours MP-20 T0.4, one species/site", ("flow_mp20_A_search_pure",), mp20_frame("0.4", "_pure"), "novel_mp20"),
        ("Ours MP-20 T0.6, raw", ("flow_mp20_A_search_t0.6",), mp20_frame("0.6", ""), "novel_mp20"),
        ("Ours MP-20 T0.6, one species/site", ("flow_mp20_A_search_t0.6_pure",), mp20_frame("0.6", "_pure"), "novel_mp20")):
    c = crit(a, own)
    stored = res
    for k in key:
        stored = stored[k]
    assert abs(c["all"]["sun"] - 100 * stored["rate_union"]) < 1e-9, (name, c["all"]["sun"], stored["rate_union"])
    rows.append((name, c))
for name, g, own in (("MatterGen (MP-20)", "mattergen", "novel_mp20"), ("DiffCSP (MP-20)", "diffcsp", "novel_mp20"),
                     ("DiffCSP++ (MP-20)", "diffcsppp", "novel_mp20"), ("CDVAE (MP-20)", "cdvae", "novel_mp20"),
                     ("ADiT (MP-20)", "adit", "novel_mp20"), ("Chemeleon-DNG (MP-20)", "chemeleon", "novel_mp20"),
                     ("Chemeleon2 RL (MP-20)", "chemeleon2_mp20", "novel_mp20"),
                     ("Chemeleon2 RL (Alex-MP-20)", "chemeleon2_alex", "novel"),
                     ("MatterGen, our samples (MP-20, control)", "mattergen_mp20_ours", "novel_mp20"),
                     ("MatterGen, our samples (Alex-MP-20)", "mattergen_alex", "novel")):
    a = pd.read_csv(GEN / g / "g1_analysis.csv")
    c = crit(a, own, decoded_col=False)
    k = g if g in res else f"ext_{g}"
    assert abs(c["all"]["sun"] - 100 * res[k]["rate_union"]) < 1e-9, (name, c["all"]["sun"], res[k]["rate_union"])
    rows.append((name, c))
out = T5_DIR / "table5_criteria.json"
out.write_text(json.dumps({n: c for n, c in rows}, indent=1))
f = lambda x: f"{x:.1f}"
print("| Model | n | Decoded | Valid+ordered (VO) | Unique | Novel (own) | Novel (union) | Stable | **S.U.N.** | "
      "VO: Unique | VO: Novel (union) | VO: Stable | **VO: S.U.N.** |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for n, c in rows:
    A, V = c["all"], c["vo"]
    print(f"| {n} | {c['n']} | {f(A['decoded'])} | {f(A['valid_ordered'])} | {f(A['unique'])} | {f(A['novel_own'])} | "
          f"{f(A['novel_union'])} | {f(A['stable'])} | **{f(A['sun'])}** | {f(V['unique'])} | {f(V['novel_union'])} | "
          f"{f(V['stable'])} | **{f(V['sun'])}** |")
print("->", out)

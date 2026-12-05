"""Check that the staged pipeline (TAG _stagetest) reproduces the single-process debug records
(TAG _debug) row by row: joint rank of the true candidate, best reconstruction AMD error (rel. 1e-6),
StructureMatcher match. Exit 1 on any difference (gates the I-f baseline chain)."""
import json, sys
from pathlib import Path
base = Path(__file__).resolve().parent
bad = n = 0
for N in ("N04", "N12"):
    ref = {json.loads(l)["row"]: json.loads(l) for l in open(base / f"pipeline_results_paper_v20261117_debug/recon_strat_n50_label/{N}/records.jsonl")}
    for l in open(base / f"pipeline_results_paper_v20261117_stagetest/recon_strat_n50_label/{N}/records.jsonl"):
        r = json.loads(l); a = ref[r["row"]]; n += 1
        same = (r["true_joint_rank"] == a["true_joint_rank"]
                and abs(r["best_recon_amd"] - a["best_recon_amd"]) <= 1e-6 * max(1.0, abs(a["best_recon_amd"]))
                and (r.get("best_match") or {}).get("sm_match") == (a.get("best_match") or {}).get("sm_match"))
        if not same:
            bad += 1
            print("DIFF", N, r["row"], r["true_joint_rank"], a["true_joint_rank"], r["best_recon_amd"], a["best_recon_amd"])
print(f"{n} rows compared, {bad} differences")
sys.exit(1 if (bad or n == 0) else 0)

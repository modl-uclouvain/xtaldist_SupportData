"""Assign each failed reconstruction to the first pipeline stage that went wrong.

Categories (first that applies):
  no_lattice / timeout
  nsg        true (N, SG) pair not among the 25 predicted pairs
  enum       true Wyckoff assignment not among the enumerated candidates
  rank       true assignment enumerated but ranked beyond the candidates passed to reconstruction (TOP_K)
  stopped    true assignment within TOP_K but never reconstructed: the geometric search stopped at an
             earlier candidate (residual below the early-stop threshold, or the 10-candidate cut-off)
  select     true candidate reconstructed but another candidate has a lower AMD residual
  species    best is the true candidate, geometry fitted (AMD residual < GEO_TOL), chem residual > CHEM_TOL
  coords     best is the true candidate, AMD residual >= GEO_TOL (coordinate search)
  match_tol  best is the true candidate, both residuals small, StructureMatcher still rejects
Usage: python failure_modes.py <out.json> <run_dir> [<run_dir> ...]  (run_dir/N02..N20/records.jsonl)
"""
import json, sys
from collections import Counter
from pathlib import Path

GEO_TOL, CHEM_TOL = 1e-3, 1e-3
TOP_K = 25
CATS = ["success", "no_lattice", "timeout", "nsg", "enum", "rank", "stopped", "select", "species", "coords",
        "match_tol"]


def category(r):
    if (r.get("best_match") or {}).get("sm_match") and not r.get("timeout") and not r.get("lattice_not_recovered"):
        return "success"
    if r.get("lattice_not_recovered"):
        return "no_lattice"
    if r.get("timeout"):
        return "timeout"
    if not r.get("true_pair_in_25"):
        return "nsg"
    if not r.get("true_wyckoff_in_candidates"):
        return "enum"
    if not r.get("true_in_top_k"):
        return "rank" if r.get("true_joint_rank", 999) > TOP_K else "stopped"
    if not r.get("best_is_true_candidate"):
        return "select"
    if (r.get("best_recon_amd") or 1) >= GEO_TOL:
        return "coords"
    if (r.get("best_recon_chem") or 0) > CHEM_TOL:
        return "species"
    return "match_tol"


def main():
    out = {}
    fp = Path(sys.argv[1])
    if fp.exists():
        raise FileExistsError(fp)
    for run in map(Path, sys.argv[2:]):
        out[str(run)] = {}
        for d in sorted(run.glob("N[0-9][0-9]")):
            recs = [json.loads(l) for l in open(d / "records.jsonl")]
            c = Counter(category(r) for r in recs)
            out[str(run)][d.name] = {k: c.get(k, 0) for k in CATS}
        tot = Counter()
        for c in out[str(run)].values():
            tot.update(c)
        out[str(run)]["overall_fraction"] = {k: tot[k] / sum(tot.values()) for k in CATS}
        print(run)
        print("   N " + " ".join(f"{k[:8]:>8}" for k in CATS))
        for n, c in out[str(run)].items():
            if n == "overall_fraction":
                continue
            print(f"  {n} " + " ".join(f"{c[k]:>8}" for k in CATS))
    fp.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

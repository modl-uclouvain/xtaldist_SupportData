"""Build latfix_20261207/merged_inv: an overlay of the run directory xtaldist_inv in which the paper's final decoder
records (eval / held-out / T3; search, retrieval and, for eval and held-out, the stage-2 solver) are replaced on the
rows rerun with the 2026-12-07 cells. Every other entry is a symbolic link to the original, so the paper's summary
scripts run unchanged with XTALDIST_INV=<merged_inv>.

Per run, each cell's records.jsonl (and the solver's s2_starts.jsonl) is copied with the lines of the "changed" rows
of latfix_20261207[/<set>]/rows/rerun_rows.json taken from the rerun; in cifs/ the structures of those rows link to the
rerun's files (a row without a structure in the rerun has none in the overlay). Control rows are not substituted (the rerun
reproduced them). A set that has not been rerun yet is copied unchanged and reported.
Usage: python build_merged.py [--only eval,heldout,t3]   (from xtaldist_inv; refuses to overwrite merged_inv)
--only: substitute only these sets (default all); the others are copied unchanged (interim builds).
"""
import glob
import json
import os
import sys
from pathlib import Path

INV = Path(".").resolve()
L = INV / "latfix_20261207"
OUT = L / "merged_inv"
RUNS = {  # overlaid run dir -> (set folder, rerun results dir name)
    "final_cc/results_eval_search": ("", "results_eval_search"),
    "final_cc/results_eval_retr": ("", "results_eval_retr"),
    "stage2_solver/results_eval_s2": ("", "results_eval_s2"),
    "final_cc/results_heldout_search": ("heldout", "results_heldout_search"),
    "final_cc/results_heldout_retr": ("heldout", "results_heldout_retr"),
    "stage2_solver/results_heldout_s2": ("heldout", "results_heldout_s2"),
    "final_cc/results_t3_search": ("t3", "results_t3_search"),
    "final_cc/results_t3_retr": ("t3", "results_t3_retr"),
}
# 2026-12-09: noise test (L1), set "l1": run dir -> (row list, rerun results dir), both relative to latfix_20261207
for _s in ("0.0", "0.01", "0.03", "0.1"):
    RUNS[f"latent/results_l1_final/sigma{_s}"] = ("l1", (f"l1/sigma{_s}/rerun_rows.json", f"l1/results_retr/sigma{_s}"))
    RUNS[f"latent/results_l1_final_search/sigma{_s}"] = ("l1", (f"l1/sigma{_s}/rerun_rows.json", f"l1/results_search/sigma{_s}"))


def read(f):
    return [json.loads(l) for l in open(f) if l.strip()] if os.path.exists(f) else []


ONLY = (sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else ["eval", "heldout", "t3", "l1"])


def main():
    if OUT.exists():
        sys.exit(f"{OUT} exists; remove it first")
    OUT.mkdir()
    anc = {"/".join(r.split("/")[:i]) for r in RUNS for i in range(1, r.count("/") + 1)}
    for e in INV.iterdir():
        if e.name not in anc and e.name != "latfix_20261207":
            (OUT / e.name).symlink_to(e)
    for a in sorted(anc, key=lambda x: x.count("/")):
        (OUT / a).mkdir()
        for e in (INV / a).iterdir():
            if f"{a}/{e.name}" not in RUNS and f"{a}/{e.name}" not in anc:
                (OUT / a / e.name).symlink_to(e)
    report = {}
    for run, (sub, rdir) in RUNS.items():
        if isinstance(rdir, tuple):  # explicit (row list, results dir) relative to latfix_20261207
            sel_f, res = L / rdir[0], L / rdir[1]
        else:
            sel_f, res = L / sub / "rows" / "rerun_rows.json", L / sub / rdir
        changed = set(json.load(open(sel_f))["changed"]) if sel_f.exists() and (sub or "eval") in ONLY else set()
        new = {n: {r["row"]: r for f in glob.glob(str(res / "*" / n)) for r in read(f)}
               for n in ("records.jsonl", "s2_starts.jsonl")}
        missing = sorted(changed - set(new["records.jsonl"]))
        if changed and missing:
            sys.exit(f"{run}: rerun records missing for {missing}")
        n_sub = 0
        for cell in sorted((INV / run).iterdir()):
            dst = OUT / run / cell.name
            dst.mkdir(parents=True)
            rows_cell = {json.loads(l)["row"] for l in open(cell / "records.jsonl") if l.strip()} & changed
            for e in cell.iterdir():
                if e.name == "cifs" and e.is_dir():
                    # structures of changed rows come from the rerun; every other file links to the original
                    (dst / "cifs").mkdir()
                    for c in e.iterdir():
                        if not any(c.name.startswith(f"row{r}_") for r in rows_cell):
                            (dst / "cifs" / c.name).symlink_to(c)
                    for r in rows_cell:
                        for c in glob.glob(str(res / "*" / "cifs" / f"row{r}_*")):
                            (dst / "cifs" / Path(c).name).symlink_to(c)
                elif e.name not in ("records.jsonl", "s2_starts.jsonl"):
                    (dst / e.name).symlink_to(e)
            for n in ("records.jsonl", "s2_starts.jsonl"):
                if not (cell / n).exists():
                    continue
                out = []
                for line in open(cell / n):
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if r["row"] in changed and n == "records.jsonl":
                        out.append(json.dumps(new[n][r["row"]])); n_sub += 1
                    elif r["row"] in changed:
                        continue  # s2_starts: replaced as a block below
                    else:
                        out.append(line.rstrip("\n"))
                if n == "s2_starts.jsonl":
                    rows_here = {json.loads(l)["row"] for l in open(cell / "records.jsonl") if l.strip()}
                    for f in glob.glob(str(res / "*" / n)):
                        out += [json.dumps(r) for r in read(f) if r["row"] in changed & rows_here]
                (dst / n).write_text("\n".join(out) + "\n")
        report[run] = {"changed_rows": len(changed), "records_substituted": n_sub}
        print(f"{run}: {n_sub} of {len(changed)} changed rows substituted" + ("" if changed else " (set not rerun yet)"))
    json.dump(report, open(OUT / "MERGE_REPORT.json", "w"), indent=1)


if __name__ == "__main__":
    main()

"""Adopt the lattice-recovery rerun (2026-12-08) in the claims registry.

The paper's inversion summaries were regenerated on the merged run directory (inversion/scripts/
run_inversion_summaries.sh -> inversion/results/20261208/). For every claim whose data file is one of the five
summaries of 20261127 / 20261201:
  pending      held-out, T3, held-out solver, oracle and graded-recovery claims (printed in red, \\pendingval) keep
               their current data file until those reruns are merged (list PENDING below);
  disappeared  extraction fails on the new file (category no longer exists, e.g. no_lattice) -> status not_printed,
               data file unchanged;
  otherwise    data -> the 20261208 file; value, printed and expected -> the new value, printed at the precision of
               the previous printed value (claims whose value is unchanged are only repointed).
Run from the repository root: python reproducibility/update_20261208_latfix.py [--dry-run]
"""
import json
import re
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[1]
TOML = R / "reproducibility" / "claims.toml"
NEW = {"inversion/results/20261127/final_inversion_summary.json": "inversion/results/20261208/final_inversion_summary.json",
       "inversion/results/20261127/summary_final_search_nodup.json": "inversion/results/20261208/summary_final_search_nodup.json",
       "inversion/results/20261127/summary_final_retr_nodup.json": "inversion/results/20261208/summary_final_retr_nodup.json",
       "inversion/results/20261127/heldout_summary.json": "inversion/results/20261208/heldout_summary.json",
       "inversion/results/20261201/stage2_pipeline_summary.json": "inversion/results/20261208/stage2_pipeline_summary.json"}
FIXED = {"ho_test_unseen", "ho_test_rare", "ho_test_rare_lat", "ho_unseen_lat", "ho_frac_seen", "t3f_rows", "t3f_N2_6",
         "t3f_N7_12", "t3f_N13_20", "t3f_p1_rows", "ho_unseen_pair25"}  # set sizes: independent of the cells
MANUAL = {"v6s2_pipeline_mcnemar": ("1.0e-19", "p=1.0\\times10^{-19}", "si")}  # printed, printed_tex, location


def pending(c):
    i = c["id"]
    if i in FIXED or (i.startswith("ho_") and "_exp_" in i):
        return False
    return bool(re.search(r"T3|t3|heldout|B2|unseen|rare|ho_", c["extract"] + i))


def fmt(old_printed, v):
    s = old_printed.replace(",", "")
    if re.fullmatch(r"-?\d+", s):
        out = f"{round(v):d}"
        return f"{int(out):,}" if "," in old_printed else out
    m = re.fullmatch(r"-?\d+\.(\d+)", s)
    return f"{v:.{len(m.group(1))}f}" if m else None


def main():
    text = TOML.read_text()
    blocks = text.split("\n[[claim]]\n")
    cache, stats = {}, {"repointed": 0, "updated": 0, "pending": 0, "not_printed": 0}
    for bi, b in enumerate(blocks):
        m = re.search(r'\ndata = "([^"]+)"', "\n" + b)
        if not m or m.group(1) not in NEW:
            continue
        cid = re.search(r'id = "([^"]+)"', b).group(1)
        ext = re.search(r'\nextract = "((?:[^"\\]|\\.)*)"', "\n" + b).group(1).encode().decode("unicode_escape")
        printed = re.search(r'\nprinted = "((?:[^"\\]|\\.)*)"', "\n" + b).group(1)
        c = {"id": cid, "extract": ext}
        if pending(c):
            stats["pending"] += 1
            continue
        for p in (m.group(1), NEW[m.group(1)]):
            if p not in cache:
                cache[p] = json.loads((R / p).read_text())
        try:
            new = eval(ext, {"d": cache[NEW[m.group(1)]]})
        except Exception:  # noqa: BLE001 - category removed in the new summary
            b = re.sub(r'\nstatus = "[^"]*"', '\nstatus = "not_printed"', b)
            b += '\nnote = "2026-12-08: category absent after the lattice-recovery rerun (no row without a cell)"'
            blocks[bi] = b; stats["not_printed"] += 1
            continue
        old = eval(ext, {"d": cache[m.group(1)]})
        b = b.replace(f'data = "{m.group(1)}"', f'data = "{NEW[m.group(1)]}"')
        if old != new:
            if cid in MANUAL:
                pr, ptex, loc = MANUAL[cid]
                b = re.sub(r'\nprinted_tex = "[^"\n]*"', "\nprinted_tex = " + json.dumps(ptex), b)
                b = re.sub(r'\nv6 = "[^"]*"', f'\nv6 = "{loc}"', b)
            else:
                pr = fmt(printed, float(new))
                assert pr is not None, (cid, printed)
            b = re.sub(r'\nprinted = "[^"\n]*"', f'\nprinted = "{pr}"', b)
            b = re.sub(r'\nvalue = "[^"\n]*"', f'\nvalue = "{pr}"', b)
            b = re.sub(r"\nexpected = [^\n]*", f"\nexpected = {float(new)!r}", b)
            stats["updated"] += 1
        else:
            stats["repointed"] += 1
        blocks[bi] = b
    print(stats)
    if "--dry-run" not in sys.argv:
        TOML.write_text("\n[[claim]]\n".join(blocks))


if __name__ == "__main__":
    main()

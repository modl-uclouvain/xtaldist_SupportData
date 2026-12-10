"""Adopt the held-out and T3 lattice-recovery reruns (2026-12-09) in the claims registry.

Summaries regenerated on the overlay with all three sets substituted (xtaldist_inv/latfix_20261207/merged_inv,
build_merged.py without --only) by inversion/scripts/run_inversion_summaries.sh -> inversion/results/20261209/.
Every claim whose data file is one of the five summaries (20261127 / 20261201 / 20261208) is repointed to 20261209,
except the oracle claims (extract reads d['oracle'], fits with the true space group and Wyckoff assignment from
heldout/oracle/t1_fit_final.jsonl), which were computed on the previous cells and stay pending until refitted.
  extraction fails on the new file (no_lattice category gone) -> status not_printed, data file unchanged;
  otherwise value, printed and expected -> the new value at the precision of the previous printed value.
Run from the repository root: python reproducibility/update_20261209_heldout_t3.py [--dry-run]
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from update_20261208_latfix import fmt  # noqa: E402

R = Path(__file__).resolve().parents[1]
TOML = R / "reproducibility" / "claims.toml"
NAMES = {"final_inversion_summary.json", "summary_final_search_nodup.json", "summary_final_retr_nodup.json",
         "heldout_summary.json", "stage2_pipeline_summary.json"}
OLD_DIRS = {"inversion/results/20261127", "inversion/results/20261201", "inversion/results/20261208"}
NEW_DIR = "inversion/results/20261209"
MANUAL = {"v6s2_unseen_pipeline_mcnemar": "0.33"}


def main():
    text = TOML.read_text()
    blocks = text.split("\n[[claim]]\n")
    cache, stats = {}, {"repointed": 0, "updated": 0, "oracle_pending": 0, "not_printed": 0}
    changed = []
    for bi, b in enumerate(blocks):
        m = re.search(r'\ndata = "([^"]+)"', "\n" + b)
        if not m:
            continue
        p = Path(m.group(1))
        if p.name not in NAMES or str(p.parent) not in OLD_DIRS:
            continue
        cid = re.search(r'id = "([^"]+)"', b).group(1)
        ext = re.search(r'\nextract = "((?:[^"\\]|\\.)*)"', "\n" + b).group(1).encode().decode("unicode_escape")
        printed = re.search(r'\nprinted = "((?:[^"\\]|\\.)*)"', "\n" + b).group(1)
        if "['oracle']" in ext:
            stats["oracle_pending"] += 1
            continue
        newp = f"{NEW_DIR}/{p.name}"
        for q in (str(p), newp):
            if q not in cache:
                cache[q] = json.loads((R / q).read_text())
        try:
            new = eval(ext, {"d": cache[newp]})
        except Exception:  # noqa: BLE001
            if 'status = "not_printed"' not in b:
                b = re.sub(r'\nstatus = "[^"]*"', '\nstatus = "not_printed"', b)
                b += '\nnote = "2026-12-09: category absent after the held-out/T3 lattice-recovery rerun (every row has a cell)"'
                blocks[bi] = b; stats["not_printed"] += 1
            continue
        old = eval(ext, {"d": cache[str(p)]})
        b = b.replace(f'data = "{p}"', f'data = "{newp}"')
        if old != new:
            pr = MANUAL.get(cid) or fmt(printed, float(new))
            assert pr is not None, (cid, printed)
            b = re.sub(r'\nprinted = "[^"\n]*"', f'\nprinted = "{pr}"', b)
            b = re.sub(r'\nvalue = "[^"\n]*"', f'\nvalue = "{pr}"', b)
            b = re.sub(r"\nexpected = [^\n]*", f"\nexpected = {float(new)!r}", b)
            stats["updated"] += 1
            changed.append((cid, printed, pr))
        else:
            stats["repointed"] += 1
        blocks[bi] = b
    print(stats)
    for c in changed:
        print("  ", *c)
    if "--dry-run" not in sys.argv:
        TOML.write_text("\n[[claim]]\n".join(blocks))


if __name__ == "__main__":
    main()

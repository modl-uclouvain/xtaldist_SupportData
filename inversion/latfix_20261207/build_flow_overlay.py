"""Overlay of the run directory for the analysis of the flow lattice-recovery rerun (2026-12-09).

latfix_20261207/flow_inv/ mirrors xtaldist_inv with links, except:
  latent/*.py            real copies (the scripts resolve their paths from __file__, so they work inside the overlay)
  latent/results_<s>_<decode>_<cfg>  merged decode dirs: each original cell dir as a real dir whose records.jsonl drops
                         the changed rows and whose cifs/ links every structure except those rows, plus a dir
                         zz_latfix with the rerun records and structures of the changed rows (control rows of the
                         rerun are not used; they reproduced the originals)
  latent/l3/<s>/         real dir: inputs linked (cache, ground truth, row lists, cell lists); analysis outputs are
                         NOT linked (they are written fresh), except files of decoder variants that are not rerun (B)
  latent/l3/gen/         real dir; ours/, hard/, ss/ empty real dirs (written by the analysis), every other entry linked
  latent/l3/gen_mp20/    real dir; ours/ empty real dir, pull/ linked
Sets: Alex-MP-20 flow_t0.4, flow_t0.4_s1 (decodes final_<cfg>, pure_<cfg>; rerun alex_<cfg>, alex_pure_<cfg>);
MP-20 flow_mp20_t0.6, flow_mp20_t0.6_s1 (decodes final_A_<cfg>, final_A_pure_<cfg>; rerun A_<cfg>, A_pure_<cfg>).
Usage (from xtaldist_inv): python latfix_20261207/build_flow_overlay.py   (refuses to overwrite flow_inv)
"""
import json
import shutil
import sys
from pathlib import Path

INV = Path(".").resolve()
L = INV / "latfix_20261207"
OUT = L / "flow_inv"
ALEX, MP20 = ["flow_t0.4", "flow_t0.4_s1"], ["flow_mp20_t0.6", "flow_mp20_t0.6_s1"]
CFGS = ["search", "retr"]
MERGE = {}  # overlay decode dir -> (original decode dir, rerun results dir, set)
for s in ALEX:
    for c in CFGS:
        MERGE[f"results_{s}_final_{c}"] = (f"results_{s}_final_{c}", f"flow/{s}/results_alex_{c}", s)
        MERGE[f"results_{s}_pure_{c}"] = (f"results_{s}_pure_{c}", f"flow/{s}/results_alex_pure_{c}", s)
for s in MP20:
    for c in CFGS:
        MERGE[f"results_{s}_final_A_{c}"] = (f"results_{s}_final_A_{c}", f"flow/{s}/results_A_{c}", s)
        MERGE[f"results_{s}_final_A_pure_{c}"] = (f"results_{s}_final_A_pure_{c}", f"flow/{s}/results_A_pure_{c}", s)
SETS = ALEX + MP20
OUTPUT_PREFIX = ("l3_analysis", "l3_summary")


def link(dst, src):
    dst.symlink_to(src)


def main():
    if OUT.exists():
        sys.exit(f"{OUT} exists")
    OUT.mkdir()
    for e in INV.iterdir():
        if e.name not in ("latent", "latfix_20261207"):
            link(OUT / e.name, e)
    lat, olat = INV / "latent", OUT / "latent"
    olat.mkdir()
    for e in lat.iterdir():
        if e.name in MERGE or e.name == "l3":
            continue
        if e.suffix == ".py":
            shutil.copy2(e, olat / e.name)
        else:
            link(olat / e.name, e)
    report = {}
    for name, (orig, rerun, s) in MERGE.items():
        changed = set(json.load(open(L / "flow" / s / "rows" / "rerun_rows.json"))["changed"])
        src, dst = lat / orig, olat / name
        dst.mkdir()
        n_old = 0
        for cell in sorted(src.iterdir()):
            if not cell.is_dir():
                link(dst / cell.name, cell)
                continue
            d = dst / cell.name
            d.mkdir()
            for e in cell.iterdir():
                if e.name == "records.jsonl":
                    keep = [l for l in open(e) if l.strip() and json.loads(l)["row"] not in changed]
                    n_old += len(keep)
                    (d / e.name).write_text("".join(keep))
                elif e.name == "cifs" and e.is_dir():
                    (d / "cifs").mkdir()
                    for c in e.iterdir():
                        if int(c.name.split("_")[0][3:]) not in changed:
                            link(d / "cifs" / c.name, c)
                else:
                    link(d / e.name, e)
        z = dst / "zz_latfix"
        (z / "cifs").mkdir(parents=True)
        new = []
        for f in (L / rerun).glob("*/records.jsonl"):
            new += [l for l in open(f) if l.strip() and json.loads(l)["row"] in changed]
        got = {json.loads(l)["row"] for l in new}
        assert got == changed, (name, sorted(changed - got)[:5])
        (z / "records.jsonl").write_text("".join(new))
        for c in (L / rerun).glob("*/cifs/row*"):
            if int(c.name.split("_")[0][3:]) in changed:
                link(z / "cifs" / c.name, c)
        report[name] = {"old_records_kept": n_old, "rerun_records": len(new), "changed": len(changed)}
        print(name, report[name], flush=True)
    l3, ol3 = lat / "l3", olat / "l3"
    ol3.mkdir()
    for e in l3.iterdir():
        if e.name in SETS or e.name in ("gen", "gen_mp20"):
            continue
        link(ol3 / e.name, e)
    for s in SETS:
        (ol3 / s).mkdir()
        for e in (l3 / s).iterdir():
            rerun_variant = ("_final_A_" in e.name or e.name.startswith(("l3_analysis_final_", "l3_summary_final_",
                             "l3_analysis_pure_", "l3_summary_pure_"))) and "_B_" not in e.name
            if e.name.startswith(OUTPUT_PREFIX) and rerun_variant:
                continue  # written fresh
            if e.name == "l3_rows.csv":
                continue  # written with the new lattice residuals
            link(ol3 / s / e.name, e)
    for g, fresh in (("gen", ("ours", "hard", "ss")), ("gen_mp20", ("ours",))):
        (ol3 / g).mkdir()
        for e in (l3 / g).iterdir():
            if e.name in fresh:
                (ol3 / g / e.name).mkdir()
            else:
                link(ol3 / g / e.name, e)
    json.dump(report, open(OUT / "OVERLAY_REPORT.json", "w"), indent=1)


if __name__ == "__main__":
    main()

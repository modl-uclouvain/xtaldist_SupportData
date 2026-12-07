"""J0. Fetch, verify and install the learned element spaces of the Materials Cloud record
doi:10.24435/materialscloud:jg-04 (record ra9n1-kvh20, CC BY 4.0).

Downloads (curl -L) element_spaces.zip, README.md and LICENSE.txt into a new empty directory, verifies the
md5 of each file against the values listed by the record, extracts the zip with member-path
checks (no absolute paths, no '..'), and copies the 86-element CSVs of the two routes used here
(structural_network, N = 10^5, and composition) into xtaldist-dev/data/gm_element_spaces/. Nothing
from the archive is executed. A manifest.json records the provenance, the sha256 of every
installed file, the row labels, the column names, the measured orthonormality deviation and
the well_determined flags.

Usage
  python fetch_element_spaces.py --workdir <new empty dir> [--zip <already downloaded zip>]
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

import numpy as np

DOI = "10.24435/materialscloud:jg-04"
RECORD = "ra9n1-kvh20"
API = f"https://archive.materialscloud.org/api/records/{RECORD}/files"
MD5 = {"element_spaces.zip": "cc14269b1baa1ec01134fa4ac383d420",
       "README.md": "3474c555a7bff19fb3db7a3d668bdc1e",
       "LICENSE.txt": "3c671401438f3a8b2d1783d42ba1fbcc"}
ROUTES = {"structural_network": "net", "composition": "comp"}
from xtaldist.embeddings import DATA_DIR  # noqa: E402  (package element tables)
DEST = DATA_DIR / "gm_element_spaces"
EXPECTED_MISSING = {"He", "Ne", "Ar", "Po", "At", "Rn", "Fr", "Ra"}  # of Z = 1-94


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def download(name, out):
    # curl -L follows the redirect to the signed object-store URL and uses the system CA bundle
    subprocess.run(["curl", "-sSfL", "--max-time", "300", "-o", str(out), f"{API}/{name}/content"],
                   check=True)


def safe_extract(zp, out):
    with zipfile.ZipFile(zp) as z:
        for m in z.infolist():
            p = Path(m.filename)
            if p.is_absolute() or ".." in p.parts:
                raise ValueError(f"unsafe member {m.filename}")
        z.extractall(out)


def read_csv(p):
    with open(p) as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", type=Path, required=True)
    ap.add_argument("--zip", type=Path, default=None, help="use an already downloaded zip")
    args = ap.parse_args()
    args.workdir.mkdir(parents=True, exist_ok=False)
    for name in MD5:
        out = args.workdir / name
        if name == "element_spaces.zip" and args.zip:
            shutil.copy(args.zip, out)
        else:
            download(name, out)
        got = md5(out)
        if got != MD5[name]:
            raise SystemExit(f"md5 mismatch for {name}: {got} != {MD5[name]}")
        print(f"{name}: md5 ok ({out.stat().st_size} B)")
    ex = args.workdir / "extracted"
    safe_extract(args.workdir / "element_spaces.zip", ex)

    from pymatgen.core.periodic_table import Element
    expected = {Element.from_Z(z).symbol for z in range(1, 95)} - EXPECTED_MISSING
    DEST.mkdir(parents=True, exist_ok=True)
    files = {}
    for sub, route in ROUTES.items():
        (DEST / sub).mkdir(exist_ok=True)
        for src in sorted((ex / "element_spaces" / sub).glob("86el_Nel*.csv")):
            if not src.stem.split("Nel")[1].isdigit():
                continue  # 86el_Nel4_directions.csv is for interpretation only
            header, rows = read_csv(src)
            els = [r[0] for r in rows]
            if set(els) != expected or len(els) != 86:
                raise SystemExit(f"{src}: element set differs from Z=1-94 minus {EXPECTED_MISSING}")
            vcols = [i for i, c in enumerate(header) if c[0] in "uz" and c[1:].isdigit()]
            M = np.array([[float(r[i]) for i in vcols] for r in rows])
            dev = float(np.abs(M.T @ M - np.eye(M.shape[1])).max())
            info = {"route": route, "dim": M.shape[1], "columns": header,
                    "orthonormality_max_abs_dev": dev}
            if "well_determined" in header:
                j = header.index("well_determined")
                info["not_well_determined"] = sorted(r[0] for r in rows if r[j].strip() in ("0", "0.0"))
            dst = DEST / sub / src.name
            if dst.exists() and sha256(dst) != sha256(src):
                raise SystemExit(f"{dst} exists with different content")
            shutil.copy(src, dst)
            info["sha256"] = sha256(dst)
            files[f"{sub}/{src.name}"] = info
            print(f"{sub}/{src.name}: d={M.shape[1]} |U^T U - I|max={dev:.1e} "
                  f"{info.get('not_well_determined', '')}")
    for name in ("README.md", "LICENSE.txt"):
        shutil.copy(args.workdir / name, DEST / f"ARCHIVE_{name}")
    manifest = {
        "doi": DOI, "record": RECORD, "record_url": f"https://archive.materialscloud.org/records/{RECORD}",
        "licence": "CC BY 4.0 (data)", "downloaded": dt.date.today().isoformat(),
        "archive_md5": MD5,
        "elements": sorted(expected, key=lambda s: Element(s).Z),
        "routes_installed": ROUTES,
        "files": files,
        "archive_files": {f"ARCHIVE_{n}": sha256(DEST / f"ARCHIVE_{n}") for n in ("README.md", "LICENSE.txt")},
    }
    (DEST / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"wrote {DEST / 'manifest.json'} ({len(files)} CSVs)")


if __name__ == "__main__":
    main()

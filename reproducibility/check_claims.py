"""Re-extract every headline number in claims.toml from its data file and compare.

Usage (from the repository root, xtaldist_env or any env with numpy + pandas):
    python reproducibility/check_claims.py            # all claims
    python reproducibility/check_claims.py e4_ e5_    # claims whose id starts with a prefix

External data (external = true) is resolved against $XTALDIST_EXTERNAL_ROOT,
default: the parent directory of the repository.
Exit code 1 if any data check fails or a data file is missing.

    python reproducibility/check_claims.py --tex      # also check the printed values in the v7 text

With --tex, every claim with status "match" and a `v6` location of main or methods must have its
printed value (or each part, split on "; ", " / ", ", ") in Paper/paper_v7.tex, and location "si" in
Paper/supplementary_v7.tex.  The location is the claim's `v7` field when set (text moved in v7), else its `v6`
field; "cut" (or any other value) skips the text check (the data check still runs).
Missing values are reported as NOTINTEX and give exit code 1.  The substring test is a necessary
condition only; short or repeated strings are listed for a manual check.
"""

from __future__ import annotations

import json
import os
import re
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
EXTERNAL = Path(os.environ.get("XTALDIST_EXTERNAL_ROOT", REPO.parent))


def load_claims() -> list[dict]:
    with open(REPO / "reproducibility" / "claims.toml", "rb") as fh:
        return tomllib.load(fh)["claim"]


def data_path(c: dict) -> Path:
    return (EXTERNAL if c.get("external") else REPO) / c["data"]


def extract(c: dict):
    path = data_path(c)
    ctx = {"np": np, "pd": pd}
    if path.suffix == ".json":
        ctx["d"] = json.loads(path.read_text())
    elif path.suffix == ".csv":
        ctx["df"] = pd.read_csv(path)
    else:
        raise ValueError(f"unsupported data type {path.suffix}")
    return eval(c["extract"], ctx)  # noqa: S307  (expressions are part of the repository)


TEX = {"main": "Paper/paper_v7.tex", "methods": "Paper/paper_v7.tex",
       "si": "Paper/supplementary_v7.tex"}  # 2026-12-09: v7 is the reference version


def norm(s: str) -> str:
    s = re.sub(r"\{,\}|\\,|\\!|~", "", s).replace("\\%", "%").replace("{", "").replace("}", "")
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)
    return re.sub(r"[\s$]", "", s)


def tex_parts(c: dict) -> list[str]:
    return [p for p in re.split(r"; | / |, ", c["printed"]) if p.strip()]


def check_tex(claims: list[dict]) -> int:
    texts = {}
    for f in set(TEX.values()):
        raw = (REPO / f).read_text()
        raw = "\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in raw.splitlines())
        texts[f] = norm(raw)
    missing, weak = [], []
    for c in claims:
        loc = c.get("v7") or c.get("v6")  # v7 location when the text moved, else the v6 one
        if c["status"] != "match" or loc not in TEX:
            continue
        txt = texts[TEX[loc]]
        parts = c.get("printed_tex") or tex_parts(c)
        if isinstance(parts, str):  # 2026-12-09: a single printed_tex string is one part, not a list of characters
            parts = [parts]
        absent = [p for p in parts if norm(p) not in txt]
        if absent:
            missing.append(c["id"])
            print(f"NOTINTEX  {c['id']:<32} loc={loc:<7} {absent}")
        elif any(len(norm(p)) < 4 or txt.count(norm(p)) > 1 for p in parts):
            weak.append(c["id"])
    print(f"\ntext check: {len(missing)} NOTINTEX, {len(weak)} short or repeated strings to check by hand")
    return len(missing)


def compare(got, c: dict) -> bool:
    exp = c["expected"]
    g = np.atleast_1d(np.asarray(got, dtype=float))
    e = np.broadcast_to(np.atleast_1d(np.asarray(exp, dtype=float)), g.shape)
    kind = c["check"]
    if kind == "eq":
        return bool(np.all(g == e))
    if kind == "approx":
        return bool(np.all(np.abs(g - e) <= c.get("tol", 0.0)))
    if kind == "rtol":
        return bool(np.all(np.abs(g - e) <= c["tol"] * np.abs(e)))
    if kind == "lt":
        return bool(np.all(g < e))
    if kind == "gt":
        return bool(np.all(g > e))
    raise ValueError(f"unknown check {kind}")


def main() -> int:
    tex = "--tex" in sys.argv
    prefixes = [a for a in sys.argv[1:] if a != "--tex"]
    claims = [c for c in load_claims() if not prefixes or c["id"].startswith(tuple(prefixes))]
    failed, paper_fix, pending = [], [], []
    for c in claims:
        if c["status"] == "untraced":
            print(f"UNTRACED  {c['id']:<32} {c.get('notes', '')}")
            continue
        if not data_path(c).exists():
            print(f"MISSING   {c['id']:<32} {data_path(c)}")
            failed.append(c["id"])
            continue
        got = extract(c)
        ok = compare(got, c)
        shown = [float(f'{x:.4g}') for x in np.atleast_1d(np.asarray(got, dtype=float))]
        print(f"{'OK  ' if ok else 'FAIL'}      {c['id']:<32} {shown}")
        if not ok:
            failed.append(c["id"])
        if c["status"] == "not_printed":
            pending.append(c)
        elif c["status"] != "match":
            paper_fix.append(c)
    if paper_fix:
        print("\nPaper text differs from the data (status != match):")
        for c in paper_fix:
            print(f"  l.{c.get('paper_line', '?')!s:<5} {c['id']:<32} printed {c['printed']!r} -> {c['value']!r}")
    if pending:
        print(f"\nRegistered, not yet printed in the paper: {len(pending)}")
    print(f"\n{len(claims)} claims, {len(failed)} data failures")
    notintex = check_tex(claims) if tex else 0
    return 1 if failed or notintex else 0


if __name__ == "__main__":
    sys.exit(main())

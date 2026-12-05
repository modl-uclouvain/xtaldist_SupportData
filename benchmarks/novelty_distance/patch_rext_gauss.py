"""Patch rext_cache last-5 dims (lc-scaled Gaussian) with the faithful
a0-scaled g_Pettifor sidecar rows after the 1-D normalisation fix.

``load_rext`` already replaces the last-5 with the gauss_cache sidecar at
read time, so this is hygiene: direct npz consumers should see the same
numbers.  Idempotent; only touches sets present in both caches.
"""
from pathlib import Path
import numpy as np
import sys

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from ndutils.paths import DATA_DIR  # noqa: E402

GAUSS = DATA_DIR / "gauss_cache"
REXT = DATA_DIR / "rext_cache"

patched, skipped = 0, []
for f in sorted(REXT.glob("*.npz")):
    g = GAUSS / f.name
    if not g.exists():
        skipped.append(f.name)
        continue
    d, s = np.load(f), np.load(g)
    rows, ok = d["rows"], d["ok"]
    if rows.shape[1] < 5 or len(s["rows"]) != len(rows):
        skipped.append(f.name + " (shape mismatch)")
        continue
    rows = rows.copy()
    rows[:, -5:] = s["rows"]
    np.savez_compressed(f, rows=rows, ok=ok)
    patched += 1

print(f"patched {patched} rext sets; skipped {skipped}")

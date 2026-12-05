"""Reuse the July Wyckoff negative-sampling caches for the rebuilt k=200 caches.
The negatives depend only on count, sg and wyckoff_hist; link them only if those
labels are identical between the old and the new cache."""
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parent.parent / "cache"
MANNEBACK = Path("/path/to/xtaldist_workspace/manneback_xtaldist_inv/xtaldist_inv/cache")
OLD = "{s}_full_mattervial_pca_d40_k200_klat200_compmattervial_cache"
NEW = "{s}_full_mattervial_pca_d40_k200_klat200_compmattervial_v20261117_cache"
NEG = "wyckoff_neg_{stem}_ma20_mc50000_to30.0_km256.pkl"

ok = True
for split in sys.argv[1:]:
    old, new = ROOT / f"{OLD.format(s=split)}.h5", ROOT / f"{NEW.format(s=split)}.h5"
    with h5py.File(old, "r") as a, h5py.File(new, "r") as b:
        assert b["cached"][:].all(), f"{new} not fully populated"
        same = all(np.array_equal(a[k][:], b[k][:]) for k in ("count", "sg", "wyckoff_hist"))
    print(f"{split}: labels identical = {same}")
    if not same:
        ok = False
        continue
    dst = ROOT / NEG.format(stem=NEW.format(s=split))
    if not dst.exists():
        dst.symlink_to(MANNEBACK / NEG.format(stem=OLD.format(s=split)))
    print(f"  {dst.name} -> {dst.resolve()}")
sys.exit(0 if ok else 1)

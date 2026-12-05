"""Copy fraction per set (exhaustive StructureMatcher labels, data/n21/labels.pkl) with bootstrap 95 % intervals
(2,000 resamples, seed 0), as quoted in the paper's copy-detection paragraph.
Run (novelty_env): python b21_copy_fractions.py -> data/n21_copy_fractions.json"""
import json, pickle, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ndutils.paths import DATA_DIR  # noqa: E402
lab = pickle.load(open(DATA_DIR / "n21" / "labels.pkl", "rb"))
rng = np.random.default_rng(0)
out = {}
for s in sorted({k[0] for k in lab}):
    y = np.array([bool(v["match"]) for k, v in sorted(lab.items()) if k[0] == s])
    b = [y[rng.integers(0, len(y), len(y))].mean() for _ in range(2000)]
    out[s] = {"n": int(len(y)), "copy_fraction": float(y.mean()), "ci95": [float(x) for x in np.percentile(b, [2.5, 97.5])]}
    print(s, out[s])
(DATA_DIR / "n21_copy_fractions.json").write_text(json.dumps(out, indent=1))

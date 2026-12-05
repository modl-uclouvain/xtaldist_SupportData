"""T4 repeatability: choose 100 of the 950 evaluation rows, stratified over N (seed 0).
5 rows per N = 2..20 (95) plus one extra row for 5 values of N drawn at random (100).
Writes rows/t4_N{NN}.npy (row indices into the test cache, same convention as eval_sets/s2_fulltest_k50)."""
import numpy as np
from pathlib import Path
SRC = Path(__file__).resolve().parent.parent / "eval_sets/s2_fulltest_k50"
rng = np.random.default_rng(0)
Ns = list(range(2, 21))
extra = set(rng.choice(Ns, 5, replace=False).tolist())
tot = 0
for n in Ns:
    rows = np.load(SRC / f"test_s2full_N{n:02d}.npy")
    k = 5 + (n in extra)
    pick = np.sort(rng.choice(rows, k, replace=False))
    np.save(Path(__file__).resolve().parent / f"rows/t4_N{n:02d}.npy", pick)
    tot += k
    print(n, pick.tolist())
print("total", tot)

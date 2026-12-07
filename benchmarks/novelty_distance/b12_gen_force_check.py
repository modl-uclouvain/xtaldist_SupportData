"""N12 (novelty reframe, step 0). Run: source novelty_env; OMP_NUM_THREADS=4 python b12_gen_force_check.py
Were the xtalmet generated structures relaxed? Single-point MACE-MP-0b3 (medium) forces and
stress on 30 random structures per generator; MP-20 test structures (DFT-relaxed) as control.
Also records wall time per structure (CPU) for cost estimates."""
import pickle, sys, time, json
from pathlib import Path
import numpy as np
sys.path.insert(0, "/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/benchmarks/novelty_distance")
from ndutils.structures import load_mp20
from pymatgen.io.ase import AseAtomsAdaptor
from mace.calculators import mace_mp
calc = mace_mp(model="/path/to/user_home/.cache/mace/macemp0b3mediummodel", device="cpu", default_dtype="float64")
N = 30
rng = np.random.default_rng(0)
sets = {}
test, _ = load_mp20("test", n=N, seed=0); sets["mp20_test"] = list(test)
for m in ["mattergen", "diffcsp", "diffcsppp", "cdvae", "adit", "chemeleon"]:
    with open(f"/path/to/xtaldist_workspace/xtaldist_development/data/xtalmet_models/{m}.pkl", "rb") as fh:
        S = pickle.load(fh)
    sets[m] = [S[i] for i in rng.choice(len(S), N, replace=False)]
out = {}
for name, S in sets.items():
    fmax, smax, t, nat = [], [], [], []
    for s in S:
        a = AseAtomsAdaptor.get_atoms(s if type(s).__name__ == "Structure" else s.copy() if hasattr(s, "lattice") else s)
        a.calc = calc
        t0 = time.time()
        f = a.get_forces(); st = a.get_stress()
        t.append(time.time() - t0)
        fmax.append(float(np.linalg.norm(f, axis=1).max())); smax.append(float(np.abs(st).max() * 160.2177)); nat.append(len(a))
    out[name] = dict(fmax=fmax, stress_gpa=smax, sec=t, natoms=nat)
    print(f"{name:10s} max|F| median {np.median(fmax):.3f} eV/A  (q10 {np.quantile(fmax,.1):.3f}, q90 {np.quantile(fmax,.9):.3f}); "
          f"frac<0.05 {np.mean(np.array(fmax)<0.05):.2f}; |stress| median {np.median(smax):.2f} GPa; "
          f"{np.mean(t):.2f} s/struct, median atoms {int(np.median(nat))}", flush=True)
json.dump(out, open(Path(__file__).resolve().parent / "data" / "n12_gen_force_check.json", "w"))

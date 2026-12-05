"""N13 full run, GPU step (NOVELTY_REFRAME_PLAN.md component C): MACE-MP-0b3 (medium) energies.

For the sets written by b13_identity.py:
  single point (energy, max force) for every structure except train_iso / train_super
  (identical energies to their source structures);
  FIRE + FrechetCellFilter relaxation (fmax 0.05 eV/A, <= 500 steps) of the first --relax-n
  structures of test and of each generator.
MACE runs in a spawned worker process; the parent kills and restarts it when a structure
exceeds its wall limit and records the structure as "timeout". Resumable per chunk.
Energy above hull and R(before, after) are computed on CPU by b13_analyze.py.

--calc esen (run with esen_env) relaxes with eSEN-30M-OMAT instead of MACE-MP-0b3 (P3).
Run (novelty_env, GPU):  python b13_energy.py [--limit 100 --tag _test] [--relax-n 5000 --rank r --nproc p]
Several processes (--rank 0..p-1, --nproc p) share the chunks without overlap.
Outputs: data/n13_full<tag>/C/<name>_{sp,relax}_<chunk>.pkl
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import pickle
import queue
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from ndutils.paths import DATA_DIR  # noqa: E402

MACE_MODEL = Path.home() / ".cache/mace/macemp0b3mediummodel"


ESEN_CKPT = Path("/path/to/xtaldist_workspace/vibroml_runs/01_codebase/VibroML/fairchem_models/esen_30m_omat.pt")


def worker(inq, outq, calc_name="mace"):
    import numpy as np
    import torch
    from ase.filters import FrechetCellFilter
    from ase.optimize import FIRE
    from pymatgen.core import Structure
    from pymatgen.io.ase import AseAtomsAdaptor
    if calc_name == "mace":
        from mace.calculators import mace_mp
        calc = mace_mp(model=str(MACE_MODEL), device="cuda", default_dtype="float64")
        dev = str(next(calc.models[0].parameters()).device)
    else:  # eSEN-30M-OMAT (fairchem 1.10, esen_env)
        from fairchem.core import OCPCalculator
        calc = OCPCalculator(checkpoint_path=str(ESEN_CKPT), cpu=False, seed=0)
        dev = str(next(calc.trainer.model.parameters()).device)
    outq.put(("ready", dev, torch.cuda.get_device_name(0)))
    while True:
        task = inq.get()
        if task is None:
            return
        kind, key, sdict = task
        try:
            a = AseAtomsAdaptor.get_atoms(Structure.from_dict(sdict))
            a.calc = calc
            e0 = float(a.get_potential_energy())
            fmax0 = float(np.linalg.norm(a.get_forces(), axis=1).max())
            res = {"energy": e0, "fmax": fmax0, "natoms": len(a)}
            if kind == "relax":
                t1 = time.time()
                opt = FIRE(FrechetCellFilter(a), logfile=None)
                conv = bool(opt.run(fmax=0.05, steps=500))
                res.update(converged=conv, steps=int(opt.nsteps), sec=time.time() - t1,
                           energy_relaxed=float(a.get_potential_energy()),
                           relaxed=AseAtomsAdaptor.get_structure(a).as_dict())
        except Exception as exc:
            res = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        outq.put(("done", key, res))


class Runner:
    def __init__(self, calc_name="mace"):
        self.calc_name = calc_name
        self.ctx = mp.get_context("spawn")
        self.start()

    def start(self):
        self.inq, self.outq = self.ctx.Queue(), self.ctx.Queue()
        self.p = self.ctx.Process(target=worker, args=(self.inq, self.outq, self.calc_name), daemon=True)
        self.p.start()
        msg = self.outq.get(timeout=600)
        print(f"[worker] model parameters on {msg[1]} ({msg[2]})", flush=True)

    def run(self, kind, key, sdict, limit):
        self.inq.put((kind, key, sdict))
        try:
            _, k, res = self.outq.get(timeout=limit)
            return res
        except queue.Empty:
            self.p.kill()
            self.p.join()
            self.start()
            return {"error": "timeout"}

    def close(self):
        self.inq.put(None)
        self.p.join(timeout=30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--relax-n", type=int, default=500)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=250)
    ap.add_argument("--timeout-sp", type=float, default=60)
    ap.add_argument("--timeout-relax", type=float, default=900)
    ap.add_argument("--tag", default="")
    ap.add_argument("--rank", type=int, default=0, help="this process takes chunks t with t %% nproc == rank")
    ap.add_argument("--nproc", type=int, default=1)
    ap.add_argument("--calc", choices=["mace", "esen"], default="mace")
    ap.add_argument("--no-sp", action="store_true", help="skip single points (relaxations only)")
    ap.add_argument("--out-subdir", default="C", help="output directory under data/n13_full<tag>/")
    args = ap.parse_args()
    t0 = time.time()
    root = DATA_DIR / f"n13_full{args.tag}"
    cdir = root / args.out_subdir
    cdir.mkdir(exist_ok=True)
    names = json.loads((root / "sets" / "_names.json").read_text())
    runner = Runner(args.calc)
    t = -1
    for name in names:
        if name in ("train_iso", "train_super"):
            continue
        with open(root / "sets" / f"{name}.pkl", "rb") as fh:
            S = pickle.load(fh)["structures"]
        if args.limit:
            S = S[:args.limit]
        jobs = [] if args.no_sp else [("sp", len(S))]
        if name == "test" or name.startswith("gen_"):
            jobs.append(("relax", min(args.relax_n, len(S))))
        for kind, n in jobs:
            limit = args.timeout_sp if kind == "sp" else args.timeout_relax
            for c0 in range(0, n, args.chunk):
                t += 1
                fp = cdir / f"{name}_{kind}_{c0:05d}.pkl"
                if t % args.nproc != args.rank or fp.exists():
                    continue
                t1 = time.time()
                out = [runner.run(kind, c0 + i, s.as_dict(), limit)
                       for i, s in enumerate(S[c0:min(c0 + args.chunk, n)])]
                tmp = fp.with_suffix(".tmp")
                with open(tmp, "wb") as fh:
                    pickle.dump({"start": c0, "results": out}, fh)
                tmp.rename(fp)
                n_err = sum("error" in r for r in out)
                print(f"[C] {name} {kind} {c0}-{c0+len(out)}: {n_err} errors/timeouts, "
                      f"{(time.time()-t1)/max(len(out),1):.2f} s/structure ({time.time()-t0:.0f}s)",
                      flush=True)
    runner.close()
    print(f"done ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()

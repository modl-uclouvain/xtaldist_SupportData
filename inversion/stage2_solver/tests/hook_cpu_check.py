"""Login-node code-path check of pipeline_hook.Context.solve (MACE on CPU for a few starts; never used for results).

Builds the true candidate of one u252 row exactly as the decoder does (orbit specs from the transport matrix of
transport_true.pkl, decoder cell of rows/<set>_inputs.pkl), runs the hook with K starts and a pool of W workers, and
checks that the per-candidate summary is complete, has no error, and that the selected free values rebuild a structure
whose L-inf residual equals sel_linf. Prints timings.

python tests/hook_cpu_check.py <inputs.pkl> <row> [K] [W] [out_dir]
"""
import json
import pickle
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import adapters as A  # noqa: E402
import mace_calc  # noqa: E402
import pipeline_hook as H  # noqa: E402
import solver as S  # noqa: E402


def main():
    import eval_pipeline_pruned as ep
    import reconstruct_optimize as ro
    inputs = pickle.load(open(sys.argv[1], "rb"))
    row = int(sys.argv[2])
    k = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    w = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    out = Path(sys.argv[5]) if len(sys.argv) > 5 else Path(tempfile.mkdtemp())
    inp = inputs[row]
    cr = inp["cache"]
    tm, comp = inp["transport"]["tm"], inp["transport"]["comp"]
    specs = ep.build_orbit_specs(cr["sg"], cr["w"], tm, A.NEL)
    lat = inp["cells"]["dec"][0]
    geom_t = A.rext_targets(cr["r_vec"])[0]
    ctx = H.Context.__new__(H.Context)  # bypasses the CUDA requirement of __init__ (test only)
    ctx.n_starts, ctx.seed, ctx.workers = k, H.SEED_DEFAULT, w
    ctx.calc = mace_calc.get_calc("small", "cpu", allow_cpu=True)
    ctx.pool = None
    ctx._new_pool()
    ctx.fh = open(out / "s2_starts.jsonl", "a")
    log = {}
    fv = ctx.solve(cr["sg"], lat, specs, geom_t, tm, comp, row, 1, True, log)
    ctx.reset()
    ok = log.get("error") is None and fv is not None
    if fv is not None:
        s = ro.build_conventional_structure(cr["sg"], lat, specs, list(fv))
        linf = float(np.max(np.abs(S.amd50(s) - geom_t[:50])))
        ok &= abs(linf - log["sel_linf"]) < 1e-9
        print(f"selected start {log['sel_start']}: rebuilt L-inf {linf:.3e}, logged {log['sel_linf']:.3e}")
    ctx.pool.terminate()
    print(json.dumps(log, indent=None, default=float))
    print(f"s2_starts.jsonl: {out / 's2_starts.jsonl'}")
    print("hook check", "PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

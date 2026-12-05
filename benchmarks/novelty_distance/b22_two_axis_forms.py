"""P10 (COMPUTE_PLAN_20261121.md): the two-axis profile (relaxation distance x novelty after
relaxation) for every R formulation, compared with the default R (F0, t = 0.03 on both axes).

x = R_f(raw, relaxed), y = R_f(relaxed, nearest training structure), MACE-MP-0b3 relaxation
(relaxed vectors from b20_relax_forms.py featurize, data/n20_relax_forms/<base>/relaxed_<set>.npz).
Thresholds are calibrated per formulation and axis on the MP-20 test set: t_f is the quantile of the
test-set distances at the fraction of test structures that F0 places below 0.03, so every
formulation assigns the same fraction of the reference set to "near" on each axis. For F0 this
reproduces t = 0.03 (control). Reported per formulation and set: the four group fractions, the
fraction of structures assigned to the same group as F0, and the Spearman correlation between the
generators' novel-relaxed fractions under f and under F0.

Run (novelty_env):  python b22_two_axis_forms.py --out data/n22_two_axis_forms.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

import b15_formulations as b15  # noqa: E402
from b20_relax_forms import BASE, FORMS, OUT as RELAXED, SETS  # noqa: E402
from ndutils.paths import DATA_DIR  # noqa: E402

T0 = 0.03
GROUPS = ["near_relaxed", "near_unrelaxed", "novel_relaxed", "novel_unrelaxed"]


def axes(form, limit=None):
    Xt, okt = b15.rows_for(form, "train")
    T, norm = b15.metric_for(form, Xt)
    Rt = T(Xt[okt])
    out = {}
    for s in SETS:
        Xr, okr = b15.rows_for(form, s)
        d = np.load(RELAXED / BASE.get(form, form) / f"relaxed_{s}.npz")
        idx, Xa, oka = d["index"], d["rows"], d["ok"]
        if limit:
            idx, Xa, oka = idx[:limit], Xa[:limit], oka[:limit]
        m = oka & okr[idx]
        x = np.full(len(idx), np.nan)
        y = np.full(len(idx), np.nan)
        x[m] = b15.pair_dist(T(Xr[idx[m]]), T(Xa[m]), norm)
        y[m] = b15.nn_dist(T(Xa[m]), Rt, norm)[0]
        out[s] = (idx, x, y)
    return out


def groups(x, y, tx, ty):
    g = np.full(len(x), -1)
    ok = np.isfinite(x) & np.isfinite(y)
    near, relaxed = y < ty, x < tx
    g[ok & near & relaxed] = 0
    g[ok & near & ~relaxed] = 1
    g[ok & ~near & relaxed] = 2
    g[ok & ~near & ~relaxed] = 3
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--forms", nargs="+", default=FORMS)
    ap.add_argument("--limit", type=int, default=None, help="first N structures per set (test runs)")
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    ref = axes("F0", args.limit)
    ix, iy = ref["test"][1], ref["test"][2]
    okt = np.isfinite(ix) & np.isfinite(iy)
    qx, qy = float((ix[okt] < T0).mean()), float((iy[okt] < T0).mean())
    ref_g = {s: dict(zip(ref[s][0], groups(ref[s][1], ref[s][2], T0, T0))) for s in SETS}
    res = {"t0": T0, "test_quantile_x": qx, "test_quantile_y": qy, "forms": {}}
    for form in ["F0"] + [f for f in args.forms if f != "F0"]:
        A = ref if form == "F0" else axes(form, args.limit)
        x, y = A["test"][1], A["test"][2]
        ok = np.isfinite(x) & np.isfinite(y)
        tx, ty = (T0, T0) if form == "F0" else (float(np.quantile(x[ok], qx)), float(np.quantile(y[ok], qy)))
        r = {"t_x": tx, "t_y": ty, "sets": {}}
        nr = {}
        for s in SETS:
            idx, xs, ys = A[s]
            g = groups(xs, ys, tx, ty)
            v = g >= 0
            gr = np.array([ref_g[s].get(i, -1) for i in idx])
            both = v & (gr >= 0)
            r["sets"][s] = {"n": int(v.sum()),
                            **{k: float((g[v] == j).mean()) for j, k in enumerate(GROUPS)},
                            "same_group_as_F0": float((g[both] == gr[both]).mean())}
            nr[s] = r["sets"][s]["novel_relaxed"]
        gens = [s for s in SETS if s != "test"]
        f0nr = [res["forms"]["F0"]["sets"][s]["novel_relaxed"] if form != "F0" else nr[s] for s in gens]
        r["spearman_novel_relaxed_vs_F0"] = float(spearmanr([nr[s] for s in gens], f0nr)[0])
        res["forms"][form] = r
        print(form, f"t_x={tx:.4g} t_y={ty:.4g}",
              {s[4:] if s.startswith("gen_") else s: (round(r["sets"][s]["novel_relaxed"], 3),
                                                      round(r["sets"][s]["same_group_as_F0"], 2)) for s in SETS},
              f"rho={r['spearman_novel_relaxed_vs_F0']:.2f}", flush=True)
    args.out.write_text(json.dumps(res, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

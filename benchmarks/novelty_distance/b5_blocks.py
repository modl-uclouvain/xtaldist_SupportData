"""N5 addendum — block-decomposed and stability-sensitive R correlations on T5.3 pairs.

The unweighted d_r = max(|dlog s|, ||d shape||_inf, |dlog a_lat|,
||d lat_shape||_inf, ||dg||_inf) is dominated by the lattice-shape block on
most polymorph pairs. This script computes per-block, partial-tuple, and
three stability-sensitive R variants against |dE_hull|:

  d_log_s        |log s_A - log s_B|
  d_crys         ||shape_A - shape_B||_inf          (crystal shape)
  d_crys_eq      ||j^(-1/3) (shape_A - shape_B)||_inf (shell-equalised shape)
  d_log_lat      |log a_lat,A - log a_lat,B|
  d_lat          ||lat_shape_A - lat_shape_B||_inf  (lattice shape)
  d_gauss        ||g_A - g_B||_inf                  (Pettifor Gaussian block)
  d_r_crystal    max(d_log_s, d_crys)               (crystal blocks only)
  d_r_lattice    max(d_log_lat, d_lat)              (lattice blocks only)
  d_r_full       full unweighted 5-block tuple
  d_r_weighted   R_w: max(d_log_s, 0.25*d_crys, 0.02*d_log_lat, 0.01*d_lat, d_gauss)
  d_r_shell_eq   R_stab: max(d_log_s, d_crys_eq, 0.01*d_r_lattice, d_gauss)
  d_r_dual       R_stab^dual: sqrt(d_log_lc^2 + d_log_a0^2 + (0.25/sqrt(k))*||d shape_lc||_2^2 + ||dg||_2^2)

Usage (xtaldist_env):
  python b5_blocks.py --n-jobs 16 --scale lc
  python b5_blocks.py --n-jobs 16 --scale a0
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from ndutils.paths import DATA_DIR, FIG_DIR, STATIC_EMB_H5  # noqa: E402
from ndutils.rfeatures import load_static_embeddings, r_descriptor  # noqa: E402
from ndutils.stats import corr_with_ci  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("b5blocks")

STRUCT_PKL = DATA_DIR / "t5_3_pair_structures.pkl"
JSON = DATA_DIR / "n5_polymorph_stability.json"

_EMB = None


def _rep_both(s):
    global _EMB
    if _EMB is None:
        _EMB = load_static_embeddings(STATIC_EMB_H5)
    try:
        r_lc = r_descriptor(s, _EMB, k=50, w_chem=0.5, scale="lc")
        r_a0 = r_descriptor(s, _EMB, k=50, w_chem=0.5, scale="a0")
        return {"lc": r_lc, "a0": r_a0}
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", type=int, default=32)
    ap.add_argument("--scale", choices=["a0", "lc", "both"], default="both")
    args = ap.parse_args()

    with open(STRUCT_PKL, "rb") as fh:
        payload = pickle.load(fh)
    structs, ids = payload["structures"], payload["ids"]
    logger.info("%d pair structures", len(structs))

    reps = Parallel(n_jobs=args.n_jobs)(
        delayed(_rep_both)(s) for s in structs)
    rep_map = {m: r for m, r in zip(ids, reps) if r is not None}
    logger.info("%d descriptors ok", len(rep_map))

    scales = ["lc", "a0"] if args.scale == "both" else [args.scale]
    for scale in scales:
        sfx = "" if scale == "a0" else "_lc"
        json_path = JSON.with_name(f"{JSON.stem}{sfx}.json")
        with open(json_path if sfx and json_path.exists() else JSON) as fh:
            src = json.load(fh)
        P = src["pairs"]
        results = src
        results["scale"] = scale
        dE = np.asarray(P["dE"])

        k_amd = int(results.get("k_amd", 50))
        j_pow = np.arange(1, k_amd + 1, dtype=float) ** (1.0 / 3.0)

        keys = ("d_log_s", "d_crys", "d_crys_eq", "d_log_lat", "d_lat", "d_gauss",
                "d_r_crystal", "d_r_lattice", "d_r_full",
                "d_r_weighted", "d_r_shell_eq", "d_r_dual")
        blocks = {k: [] for k in keys}
        keep = []
        for i, (a, b) in enumerate(zip(P["mat_id_A"], P["mat_id_B"])):
            pa, pb = rep_map.get(a), rep_map.get(b)
            if pa is None or pb is None:
                continue
            keep.append(i)
            ra, rb = pa[scale], pb[scale]
            ra_lc, rb_lc = pa["lc"], pb["lc"]
            ra_a0, rb_a0 = pa["a0"], pb["a0"]

            ds = abs(np.log(ra["a0"]) - np.log(rb["a0"]))
            dc_vec = np.abs(ra["crystal_shape"] - rb["crystal_shape"])
            dc = float(np.max(dc_vec))
            dc_eq = float(np.max(dc_vec / j_pow))
            dl = abs(np.log(ra["a0_lat"]) - np.log(rb["a0_lat"]))
            dt = float(np.max(np.abs(ra["lattice_shape"] - rb["lattice_shape"])))
            dg = float(np.max(np.abs(ra["gaussian"] - rb["gaussian"])))

            d_crys_max = max(ds, dc)
            d_lat_max = max(dl, dt)
            d_full = max(ds, dc, dl, dt, dg)
            d_weighted = max(ds, 0.25 * dc, 0.02 * dl, 0.01 * dt, dg)
            d_shell_eq = max(ds, dc_eq, 0.01 * d_lat_max, dg)

            ds_lc = abs(np.log(ra_lc["a0"]) - np.log(rb_lc["a0"]))
            ds_a0 = abs(np.log(ra_a0["a0"]) - np.log(rb_a0["a0"]))
            dc_rms = float(np.linalg.norm(
                ra["crystal_shape"] - rb["crystal_shape"])) / np.sqrt(k_amd)
            dg_l2 = float(np.linalg.norm(ra["gaussian"] - rb["gaussian"]))
            d_dual = float(np.sqrt(
                ds_lc ** 2 + ds_a0 ** 2 + (0.25 * dc_rms) ** 2 + dg_l2 ** 2))

            blocks["d_log_s"].append(ds)
            blocks["d_crys"].append(dc)
            blocks["d_crys_eq"].append(dc_eq)
            blocks["d_log_lat"].append(dl)
            blocks["d_lat"].append(dt)
            blocks["d_gauss"].append(dg)
            blocks["d_r_crystal"].append(d_crys_max)
            blocks["d_r_lattice"].append(d_lat_max)
            blocks["d_r_full"].append(d_full)
            blocks["d_r_weighted"].append(d_weighted)
            blocks["d_r_shell_eq"].append(d_shell_eq)
            blocks["d_r_dual"].append(d_dual)

        dEk = dE[keep]
        check = np.asarray(blocks["d_r_full"])
        if "d_r" in P:
            stored_dr = np.asarray(P["d_r"])[keep]
            logger.info("[%s] recomputed d_r_full vs stored d_r: max|diff|=%.3e",
                        scale, np.abs(check - stored_dr).max())

        win = {"log_s": 0, "crys": 0, "log_lat": 0, "lat": 0, "gauss": 0}
        for i in range(len(keep)):
            vals = [blocks["d_log_s"][i], blocks["d_crys"][i],
                    blocks["d_log_lat"][i], blocks["d_lat"][i],
                    blocks["d_gauss"][i]]
            win[["log_s", "crys", "log_lat", "lat", "gauss"][int(np.argmax(vals))]] += 1
        logger.info("[%s] winning block fractions (unweighted): %s",
                    scale, {k: round(v / len(keep), 3) for k, v in win.items()})

        win_eq = {"log_s": 0, "crys_eq": 0, "lat_eps": 0, "gauss": 0}
        for i in range(len(keep)):
            vals = [blocks["d_log_s"][i], blocks["d_crys_eq"][i],
                    0.01 * blocks["d_r_lattice"][i], blocks["d_gauss"][i]]
            win_eq[["log_s", "crys_eq", "lat_eps", "gauss"][int(np.argmax(vals))]] += 1
        logger.info("[%s] winning block fractions (R_stab): %s",
                    scale, {k: round(v / len(keep), 3) for k, v in win_eq.items()})

        for name, arr in blocks.items():
            c = corr_with_ci(dEk, np.asarray(arr))
            results["correlations"][name] = c
            results["pairs"][name] = arr
            logger.info("[%s] |dE| vs %-14s r=%.4f rho=%.4f r_CI=[%.3f,%.3f] rho_CI=[%.3f,%.3f]",
                        scale, name, c["pearson_r"], c["spearman_rho"],
                        *c["bootstrap_ci_95"], *c["spearman_ci_95"])

        for base_key in ("d_amd", "d_r", "d_chamfer", "d_emd", "d_mv_pool", "d_mace"):
            if base_key in results["pairs"]:
                c = corr_with_ci(dEk, np.asarray(results["pairs"][base_key])[keep])
                results["correlations"][base_key] = c
                logger.info("[%s] |dE| vs %-14s r=%.4f rho=%.4f r_CI=[%.3f,%.3f] rho_CI=[%.3f,%.3f]",
                            scale, base_key, c["pearson_r"], c["spearman_rho"],
                            *c["bootstrap_ci_95"], *c["spearman_ci_95"])

        results["block_win_fraction"] = {k: v / len(keep)
                                         for k, v in win.items()}
        results["block_win_fraction_stab"] = {k: v / len(keep)
                                              for k, v in win_eq.items()}
        results["block_medians"] = {k: float(np.median(blocks[k])) for k in keys}
        with open(json_path, "w") as fh:
            json.dump(results, fh, indent=1)
        logger.info("updated %s", json_path)

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        panel_Order = ["d_r", "d_r_shell_eq", "d_chamfer", "d_mv_pool", "d_mace"]
        panels = [m for m in panel_Order if m in results["pairs"]]
        fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.6),
                                 sharey=True)
        if len(panels) == 1:
            axes = [axes]
        labels = {
            "d_r": r"$R$ (unweighted)",
            "d_r_shell_eq": r"$R_{\mathrm{stab}}$ (shell-eq.)",
            "d_chamfer": "Chamfer (GNN)",
            "d_mv_pool": "pooled MatterVial",
            "d_mace": "MACE-MP-0b3",
        }
        for ax, m in zip(axes, panels):
            arr = np.asarray(results["pairs"][m], float)
            mask = np.isfinite(dEk) & np.isfinite(arr)
            ax.scatter(arr[mask], dEk[mask], s=4, alpha=0.25, c="0.35")
            c = results["correlations"][m]
            ax.set_xlabel(labels[m])
            ax.set_title(f"$r={c['pearson_r']:.3f}$  $(\\rho={c['spearman_rho']:.3f})$",
                         fontsize=9.5)
        axes[0].set_ylabel(r"$|\Delta E_{\mathrm{hull}}|$ (eV/atom)")
        fig.suptitle("Polymorph energy differences vs. distance metrics (T5.3 pairs)")
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(FIG_DIR / f"novelty_n5_stability{sfx}.{ext}", dpi=200)
        logger.info("Figure written to %s",
                    FIG_DIR / f"novelty_n5_stability{sfx}.pdf")

    # Also verify N3 rigid-isometry and supercell invariance for R_w and R_stab
    from scipy.spatial.distance import cdist
    from ndutils.rfeatures import N_GAUSS, append_gauss
    from ndutils.stats import memorization_auc

    k = 50
    w_weighted = np.concatenate([
        [1.0], np.full(k, 0.25), [0.02], np.full(k, 0.01), np.ones(N_GAUSS)
    ])
    w_stab = np.concatenate([
        [1.0], (np.arange(1, k + 1, dtype=float) ** (-1.0 / 3.0)),
        [0.01], np.full(k, 0.01), np.ones(N_GAUSS)
    ])
    for scale in scales:
        sfx = "" if scale == "a0" else "_lc"
        cache = DATA_DIR / "n1_cache" / f"mp20_k50_w0.5{sfx}"
        n3_dir = DATA_DIR / f"n3_cache{sfx}"
        d_tr = np.load(cache / "train_20000.npz")
        F_tr, ok_tr = append_gauss(d_tr["rows"], d_tr["ok"], "train_20000")
        F_tr = F_tr[ok_tr]
        d_nv = np.load(n3_dir / "mp20_novel_5000.npz")
        F_nv, ok_nv = append_gauss(d_nv["rows"], d_nv["ok"], "mp20_test_5000")
        F_nv = F_nv[ok_nv]
        for tag, eq_npz, gname in [
            ("iso", "mp20_equiv_3000.npz", "equiv_iso"),
            ("sc", "mp20_equiv_3000_sc.npz", "equiv_sc"),
        ]:
            d_eq = np.load(n3_dir / eq_npz)
            F_eq, ok_eq = append_gauss(d_eq["rows"], d_eq["ok"], gname)
            F_eq = F_eq[ok_eq]
            for vname, wvec in [("R_weighted", w_weighted), ("R_stab", w_stab)]:
                dnv = cdist(F_nv * wvec, F_tr * wvec, "chebyshev").min(1)
                deq = cdist(F_eq * wvec, F_tr * wvec, "chebyshev").min(1)
                m = memorization_auc(dnv, deq)
                logger.info("N3 [%s/%s] %-10s: AUC=%.4f med_equiv=%.3e q95_equiv=%.3e med_novel=%.4f",
                            scale, tag, vname, m["auc"], m["median_equiv"],
                            float(np.quantile(deq, 0.95)), m["median_novel"])


if __name__ == "__main__":
    main()

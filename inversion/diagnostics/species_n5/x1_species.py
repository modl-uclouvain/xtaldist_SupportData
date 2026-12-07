"""X1 (COMPUTE_PLAN_20261121.md, 2026-11-23, approved): species-assignment failures at N = 5.

For every N = 5 row of a reconstruction run, on the stored reconstructed geometry (best CIF):
enumerate all element-to-orbit assignments consistent with the reconstructed composition and
score each against the R_ext AMD_chem target with two scorers,
  xt     : xtaldist.fusion.compute_amd_late_fusion (completes the trailing equidistant shell),
  solver : the scoring inside reconstruct_optimize.optimize_chemistry_exact (cuts the trailing
           shell at k; re-implemented here line for line).
Also: xt loss of the true structure (does the featuriser reproduce the stored target?), and
which assignment matches the true structure (StructureMatcher, pipeline settings).
The true structure is used only for this diagnosis.

Run (orb_env, PYTHONPATH=xtaldist-dev/src):
  python x1_species.py <run_dir>/N05 <cache.h5> <parquet> <out.json> [category]
  (optional category: score only rows of that failure category, e.g. species, for other N)
"""
import itertools
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from scipy.spatial import cKDTree

INV = Path("/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv")
sys.path.insert(0, str(INV / "common"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "failure_modes"))
from alexandria_dataset import load_element_embeddings  # noqa: E402
from failure_modes import category  # noqa: E402
from xtaldist.fusion import compute_amd_late_fusion  # noqa: E402
from xtaldist.io import structure_site_embeddings  # noqa: E402

K = 50
SM = StructureMatcher(primitive_cell=True, scale=False, attempt_supercell=True)


def xt_loss(s, target, ed):
    _, chem = compute_amd_late_fusion(s, structure_site_embeddings(s, ed), 0.0, k=K)
    return float(np.sum((chem[:K] - target[:K]) ** 2))


def solver_loss(s, target, ed):
    """Copy of optimize_chemistry_exact._score_site_emb (truncated trailing shell)."""
    n = len(s)
    cell = np.array(s.lattice.matrix, dtype=float)
    frac = np.mod(s.cart_coords @ np.linalg.inv(cell), 1.0)
    cart = frac @ cell
    imgs = [cart + np.array([a, b, c]) @ cell
            for a in range(-3, 4) for b in range(-3, 4) for c in range(-3, 4)]
    d, idx = cKDTree(np.vstack(imgs)).query(cart, k=K + 1)
    d, tgt = d[:, 1:], idx[:, 1:] % n
    emb = np.array([ed[sp.symbol] for sp in s.species])
    de = np.sqrt(np.sum((emb[:, None, :] - emb[tgt]) ** 2, axis=-1) + 1e-16)
    rows = np.zeros((n, K))
    for i in range(n):
        start = 0
        for e in range(1, K + 1):
            if e == K or (d[i, e] - d[i, start]) > 1e-3:
                rows[i, start:e] = de[i, start:e].mean()
                start = e
    return float(np.sum((rows.mean(axis=0) - target[:K]) ** 2))


def assignments(s):
    orbits = SpacegroupAnalyzer(s, symprec=1e-3).get_symmetrized_structure().equivalent_indices
    counts = {el.symbol: int(round(v)) for el, v in s.composition.items()}
    els = sorted(counts)
    for combo in itertools.product(els, repeat=len(orbits)):
        c = {e: 0 for e in els}
        for o, e in zip(orbits, combo):
            c[e] += len(o)
        if c != counts:
            continue
        sp = [None] * len(s)
        for o, e in zip(orbits, combo):
            for i in o:
                sp[i] = e
        yield combo, Structure(s.lattice, sp, s.frac_coords)


def main(run_dir, cache, parquet, out, only=None):
    run_dir = Path(run_dir)
    _, ed = load_element_embeddings(embedding="mattervial_pca", pca_dim=15)
    gt_df = pd.read_parquet(parquet, columns=["positions", "cell", "atomic_numbers"])
    gt_df = gt_df[gt_df["atomic_numbers"].apply(len) >= 2].reset_index(drop=True)
    recs = [json.loads(line) for line in open(run_dir / "records.jsonl") if line.strip()]
    res = []
    with h5py.File(cache, "r") as f:
        for r in recs:
            cat = category(r)
            if only and cat != only:
                continue
            cif = run_dir / "cifs" / f"row{r['row']}_best.cif"
            if not cif.exists():
                continue
            target = f["r_vector"][r["row"]].astype(np.float64)[1 + K:1 + 2 * K]
            g = gt_df.iloc[r["row"]]
            gt = Structure(np.vstack(g["cell"]), [int(z) for z in g["atomic_numbers"]],
                           np.vstack(g["positions"]), coords_are_cartesian=True)
            rec = Structure.from_file(cif)
            rows = []
            for combo, s in assignments(rec):
                rows.append({"assign": combo, "xt": xt_loss(s, target, ed),
                             "solver": solver_loss(s, target, ed), "match": bool(SM.fit(gt, s)),
                             "chosen": bool(SM.fit(rec, s))})
            true_rows = [x for x in rows if x["match"]]
            chosen = [x for x in rows if x["chosen"]]
            rk = lambda key, x: 1 + sum(y[key] < x[key] - 1e-12 for y in rows)
            res.append({
                "row": r["row"], "sg": r["true_sg"], "category": cat,
                "xt_true_structure": xt_loss(gt, target, ed),
                "n_assignments": len(rows),
                "true_assignment_found": bool(true_rows),
                "true_xt": true_rows[0]["xt"] if true_rows else None,
                "true_solver": true_rows[0]["solver"] if true_rows else None,
                "true_rank_xt": rk("xt", true_rows[0]) if true_rows else None,
                "true_rank_solver": rk("solver", true_rows[0]) if true_rows else None,
                "chosen_xt": chosen[0]["xt"] if chosen else None,
                "chosen_solver": chosen[0]["solver"] if chosen else None,
                "min_xt": min(x["xt"] for x in rows) if rows else None,
                "min_solver": min(x["solver"] for x in rows) if rows else None,
                "n_tied_min_xt": sum(abs(x["xt"] - min(y["xt"] for y in rows)) < 1e-9 for x in rows),
                "assignments": rows,
            })
            x = res[-1]
            print(x["row"], x["sg"], cat, f"xt(true struct)={x['xt_true_structure']:.2e}",
                  f"n={x['n_assignments']}", "true rank xt/solver", x["true_rank_xt"], x["true_rank_solver"],
                  "true xt/solver", x["true_xt"], x["true_solver"], "chosen xt/solver",
                  x["chosen_xt"], x["chosen_solver"], flush=True)
    Path(out).write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main(*sys.argv[1:])

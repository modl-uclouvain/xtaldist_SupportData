"""E14(a) — MACE-MP-0b3 energies for the MP-20 eval and train sets.

Computes MACE-MP-0b3 total energies on

  - the 5,000-structure MP-20 eval set (val split, N1--N8 convention)
  - a 3,000-structure subsample of the 20,000-structure train set, used
    to fit per-element energy references E_i by least squares so the
    MACE total energy can be reported as a formation energy per atom
    on the MP-20 convention:
        E_form_pred = (E_mace - sum_i n_i E_ref_i) / N

The element-reference fit solves min ||C mu - y|| over the train
subsample where C is the (n_structures x n_elements) composition
matrix and y the MACE energies; systematic per-element offsets of the
MLIP are absorbed into mu, leaving structure-sensitive error.

Outputs
-------
  data/e14_cache/mace_energies_eval_5000.parquet
      material_id, E_mace_total, n_atoms, E_form_pred_per_atom,
      E_form_true_per_atom, abs_err_per_atom, e_above_hull, band_gap
  data/e14_cache/mace_energies_train3000.parquet
      same minus the error columns, used to fit E_ref
  data/e14_cache/element_refs.json   fitted E_ref per element

Environment: orb_env (mace, torch, pymatgen, ase).  Weights are cached
in ~/.cache/mace/macemp0b3mediummodel.  Intended as a SLURM GPU job
but runs on CPU (~30--60 min for 5k structures, batch inference).

Usage:
    python e14_mace_energies.py [--device cuda] [--n-train 3000]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from ndutils.structures import load_mp20  # noqa: E402
from ndutils.paths import DATA_DIR  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("e14mace")

OUT_DIR = DATA_DIR / "e14_cache"
# MACE-MP-0b3 medium, cached locally; mace_mp(model="medium") resolves to
# the older MP-0a checkpoint, so the file is given explicitly.
MODEL = str(Path.home() / ".cache" / "mace" / "macemp0b3mediummodel")


def mace_energies(structures, device: str, batch_size: int = 32):
    """Total energies via the MACE-MP ASE calculator, batched."""
    from mace.calculators import mace_mp
    from ase import Atoms

    calc = mace_mp(model=MODEL, device=device,
                   default_dtype="float64")
    energies = np.full(len(structures), np.nan)
    for i, s in enumerate(structures):
        try:
            a = Atoms(
                numbers=[site.specie.Z for site in s],
                positions=np.asarray(s.cart_coords, float),
                cell=np.asarray(s.lattice.matrix, float),
                pbc=True,
            )
            a.calc = calc
            energies[i] = a.get_potential_energy()
        except Exception as exc:  # noqa: BLE001
            logger.warning("row %d failed: %s", i, exc)
        if (i + 1) % 200 == 0:
            logger.info("%d/%d done", i + 1, len(structures))
    return energies


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-train", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---------- train subsample for element-reference fit ----------
    train_s, train_lab = load_mp20("train", n=20000, seed=42)
    rng = np.random.default_rng(args.seed)
    idx = np.sort(rng.choice(len(train_s), size=min(args.n_train,
                                                   len(train_s)),
                             replace=False))
    tr_sub = [train_s[i] for i in idx]
    tr_lab = train_lab.iloc[idx].reset_index(drop=True)
    logger.info("train subsample: %d structures", len(tr_sub))
    E_tr = mace_energies(tr_sub, args.device)
    pd.DataFrame({
        "material_id": tr_lab["material_id"],
        "n_atoms": [len(s) for s in tr_sub],
        "E_mace_total": E_tr,
    }).to_parquet(OUT_DIR / "mace_energies_train3000.parquet")

    # element reference fit: solve C mu = E_mace by least squares
    # (element references can be negative)
    from pymatgen.core import Element
    elems = sorted({z for s in tr_sub for z in
                    s.atomic_numbers}, key=int)
    elem_idx = {z: j for j, z in enumerate(elems)}
    C = np.zeros((len(tr_sub), len(elems)))
    for i, s in enumerate(tr_sub):
        for z in s.atomic_numbers:
            C[i, elem_idx[z]] += 1
    ok = np.isfinite(E_tr)
    mu, *_ = np.linalg.lstsq(C[ok], E_tr[ok], rcond=None)
    refs = {Element.from_Z(z).symbol: float(mu[j])
            for z, j in elem_idx.items()}
    resid = C[ok] @ mu - E_tr[ok]
    logger.info("element-ref fit: %d elements, RMS resid %.4f eV",
                len(refs), float(np.sqrt((resid ** 2).mean())))
    with open(OUT_DIR / "element_refs.json", "w") as fh:
        json.dump(refs, fh, indent=2)

    # ---------- eval ------------------------------------------------
    eval_s, eval_lab = load_mp20("val", n=5000, seed=42)
    logger.info("eval: %d structures", len(eval_s))
    E_ev = mace_energies(eval_s, args.device)

    mu_vec = np.array([refs.get(Element.from_Z(z).symbol, np.nan)
                       for z in elems])
    def form_pred(s, e):
        tot = sum(refs[Element.from_Z(z).symbol] for z in
                  s.atomic_numbers if Element.from_Z(z).symbol in refs)
        return (e - tot) / len(s) if np.isfinite(e) else np.nan

    rows = []
    for i, (s, e) in enumerate(zip(eval_s, E_ev)):
        ef_true = eval_lab["formation_energy_per_atom"].iloc[i]
        ef_pred = form_pred(s, e)
        rows.append({
            "material_id": eval_lab["material_id"].iloc[i],
            "n_atoms": len(s),
            "E_mace_total": e,
            "E_form_pred_per_atom": ef_pred,
            "E_form_true_per_atom": ef_true,
            "abs_err_per_atom": (abs(ef_pred - ef_true)
                                 if np.isfinite(e) else np.nan),
            "e_above_hull": eval_lab["e_above_hull"].iloc[i],
            "band_gap": eval_lab["band_gap"].iloc[i],
        })
    df = pd.DataFrame(rows)
    df.to_parquet(OUT_DIR / "mace_energies_eval_5000.parquet")
    logger.info("eval |err|/atom: median %.4f mean %.4f (n=%d finite)",
                float(df["abs_err_per_atom"].median()),
                float(df["abs_err_per_atom"].mean()),
                int(np.isfinite(df["abs_err_per_atom"]).sum()))
    logger.info("wrote %s", OUT_DIR)


if __name__ == "__main__":
    main()

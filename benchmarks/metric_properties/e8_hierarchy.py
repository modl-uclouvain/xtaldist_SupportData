#!/usr/bin/env python3
"""
E8: Chemical-hierarchy statistics at scale  (Theoretical Properties suite)
============================================================================
Manuscript reference: paper_v1.tex, Section "Chemical-hierarchy statistics at
scale (E8)" (\\label{sec:hierarchy}).

Two parts
---------
PART 1 -- the six-perovskite worked example. Verifies the three physically
motivated ordering inequalities I, II, III of the manuscript on the MP
structures in tests/cifs, with the paper's settings (MatterVial Global
embedding, w_chem = 0.5, k = 50). Reported for both fusion modes, because the
outcome depends on that choice.

PART 2 -- the scaled experiment (~100 prototype families). The key
methodological point of E8 is that triplets are **constructed** from database
base structures rather than extracted as random triples: the physical ordering
is then guaranteed by construction, and the experiment tests only whether R
preserves it.

  For each base structure S0 we build three kinds of triplet
  (S0, S_mid, S_far) whose ground-truth ordering is
  d(S0, S_mid) < d(S0, S_far):

  (a) Controlled distortion -- one fixed random displacement pattern u
      (seeded per family) applied with a small and a larger amplitude
      (1% and 5% of the characteristic length). The cell is held fixed, so
      S_far is a strictly larger perturbation along the *same* mode.
      Generalises inequality II. Monotonicity in amplitude is what makes this
      a ground truth, and it is exactly the Lipschitz behaviour measured in E2.

  (b) Single-site substitution -- one element is replaced by a chemically
      *near* element (small embedding distance) for S_mid and by a chemically
      *far* element (large embedding distance) for S_far. Geometry is held
      exactly fixed, so the ordering is driven purely by chemical distance in
      embedding space. Generalises inequality I.

  (c) Double vs single substitution -- S_mid substitutes one element, S_far
      substitutes that same element *plus* a second one, so the single
      substitution is a strict subset of the double. Generalises inequality III.

  Distance: the paper's late-fusion combination with lambda = w_chem,
      D(lambda) = (1-lambda)*||dAMD_geom||_inf + lambda*||dAMD_chem||_inf,
  swept over lambda in {0, 0.25, 0.5, 0.75, 1.0}. The primitive-lattice block is
  excluded deliberately: every constructed triplet holds the cell fixed, so that
  block is identical across the triplet and contributes nothing.

  Statistics: pass rate with bootstrap 95% CIs, stratified by triplet type and
  lambda. The bootstrap resamples **families**, not individual triplets, because
  triplets built from the same base structure are correlated.

  Ties (d_mid == d_far exactly) are counted as FAILURES, since the inequality is
  strict, and are also reported separately -- at lambda = 0 the substitution
  triplets are exactly tied by construction (identical geometry), which is the
  expected and informative outcome.

Note on the constructed structures: substituted variants are synthetic probes of
the metric's ordering, not claims of thermodynamic stability. The ground-truth
ordering comes from the embedding distance used by the metric itself, so the test
is self-consistent by construction.

Outputs: figures/e8_hierarchy.json
"""
from __future__ import annotations

import argparse
import json
import os
import string
import time
import warnings
from collections import Counter, defaultdict
from functools import reduce
from math import gcd
from pathlib import Path

import numpy as np
from pymatgen.core import Structure

import e1_supercell_safety as e1
from xtaldist.core import calculate_distance, characteristic_length
from xtaldist.embeddings import Embedding, load_embeddings
from xtaldist.fusion import FusionMode, compute_amd_late_fusion, late_fusion_distance
from xtaldist.gaussian import DEFAULT_SIGMAS, compute_gaussian_block
from xtaldist.io import structure_site_embeddings

warnings.filterwarnings("ignore")

_HERE = Path(__file__).parent
DEFAULT_FIGURES_DIR = _HERE / "figures"
def _default_parquet_dir() -> Path:
    """Alex-MP-20 directory (HuggingFace: OMatG/Alex-MP-20).

    Resolution order: $ALEX_MP20_DIR, then <repo>/data/alex_mp_20/. Override on
    the command line with --parquet-dir.
    """
    env = os.environ.get("ALEX_MP20_DIR")
    return Path(env) if env else _HERE.parents[1] / "data" / "alex_mp_20"


DEFAULT_PARQUET_DIR = _default_parquet_dir()
CIF_DIR = _HERE / ".." / ".." / "tests" / "cifs"

LAMBDAS = [0.0, 0.25, 0.5, 0.75, 1.0]
TRIPLET_TYPES = ["a_distortion", "b_substitution", "c_double_substitution"]

# type (a) mode amplitudes, as a fraction of the characteristic length
AMP_MID, AMP_FAR = 0.01, 0.05

# Known prototypes, keyed by (anonymised stoichiometry, space group). The
# anonymised formula uses counts sorted ascending, so e.g. a full Heusler
# X2YZ -> counts (1,1,2) -> "ABC2".
CURATED_PROTOTYPES = {
    ("ABC3", "Pm-3m"): "cubic perovskite",
    ("ABC3", "Pnma"): "GdFeO3 perovskite",
    ("ABC3", "R-3c"): "rhombohedral perovskite",
    ("AB2C4", "Fd-3m"): "spinel",
    ("AB2C4", "Imma"): "distorted spinel",
    ("AB", "Fm-3m"): "rocksalt",
    ("AB", "P6_3mc"): "wurtzite",
    ("AB", "F-43m"): "zincblende",
    ("AB", "Pm-3m"): "CsCl",
    ("AB", "P4/mmm"): "CuAu (L1_0)",
    ("AB2", "Fm-3m"): "fluorite",
    ("AB2", "P4_2/mnm"): "rutile",
    ("AB2", "P-3m1"): "CdI2 layered",
    ("A2B3", "R-3c"): "corundum",
    ("ABC2", "R-3m"): "delafossite",
    ("ABC2", "Fm-3m"): "Heusler / antifluorite",
    ("ABC", "F-43m"): "half-Heusler",
    ("AB3", "Pm-3m"): "Cu3Au (L1_2)",
    ("AB3", "Im-3"): "skutterudite",
}


# ─────────────────────────────────────────────────────────────────────────────
# Family selection
# ─────────────────────────────────────────────────────────────────────────────
def anon_formula(atomic_numbers) -> str:
    c = Counter(int(z) for z in atomic_numbers)
    vals = sorted(c.values())
    g = reduce(gcd, vals)
    vals = [v // g for v in vals]
    return "".join(f"{string.ascii_uppercase[i]}{'' if n == 1 else n}"
                   for i, n in enumerate(vals))


def load_records(parquet_dir: Path, splits) -> list[dict]:
    import pyarrow.parquet as pq
    cols = ["positions", "cell", "atomic_numbers", "material_id", "space_group"]
    out = []
    for split in splits:
        p = parquet_dir / f"{split}.parquet"
        if not p.exists():
            continue
        for batch in pq.read_table(p, columns=cols).to_batches():
            out.extend(batch.to_pylist())
    return out


def select_families(records, n_families: int, max_per_sg: int = 6,
                    max_sites: int = 12, seed: int = 0) -> list[dict]:
    """Pick one base structure per (anon-formula, space-group) family.

    Curated prototypes first, then the most populated remaining classes, with a
    cap per space group so the selection stays chemically and structurally
    diverse rather than collapsing onto one symmetry.
    """
    by_class = defaultdict(list)
    for r in records:
        if len(r["atomic_numbers"]) > max_sites:
            continue
        if len(set(int(z) for z in r["atomic_numbers"])) < 2:
            continue                       # need >= 2 elements for (c)
        by_class[(anon_formula(r["atomic_numbers"]), r["space_group"])].append(r)

    rng = np.random.default_rng(seed)
    chosen, sg_count = [], Counter()

    def take(key, name):
        cands = by_class.get(key)
        if not cands:
            return False
        if sg_count[key[1]] >= max_per_sg:
            return False
        # prefer Materials Project provenance, then the smallest cell
        cands = sorted(cands, key=lambda r: (not r["material_id"].startswith("mp-"),
                                             len(r["atomic_numbers"])))
        base = cands[0]
        chosen.append({"family_key": f"{key[0]}|{key[1]}", "anon": key[0],
                       "space_group": key[1], "prototype": name,
                       "n_in_class": len(cands), "record": base})
        sg_count[key[1]] += 1
        return True

    for key, name in CURATED_PROTOTYPES.items():
        take(key, name)
    # fill with the most populated remaining classes
    for key, cands in sorted(by_class.items(), key=lambda kv: -len(kv[1])):
        if len(chosen) >= n_families:
            break
        if any(c["family_key"] == f"{key[0]}|{key[1]}" for c in chosen):
            continue
        take(key, "unnamed")
    return chosen[:n_families]


# ─────────────────────────────────────────────────────────────────────────────
# Triplet construction
# ─────────────────────────────────────────────────────────────────────────────
def distortion_variants(s0: Structure, rng: np.random.Generator):
    """One fixed random displacement mode at two amplitudes (cell held fixed)."""
    u = rng.normal(0.0, 1.0, (len(s0), 3))
    u /= max(np.linalg.norm(u), 1e-12)
    u *= np.sqrt(len(s0))                       # unit RMS displacement per atom
    lc = characteristic_length(s0)
    mk = lambda amp: Structure(s0.lattice, s0.species,
                               s0.cart_coords + amp * lc * u,
                               coords_are_cartesian=True)
    return mk(AMP_MID), mk(AMP_FAR)


def substitute(s0: Structure, mapping: dict) -> Structure:
    """Replace element labels, holding every atomic position exactly fixed."""
    sp = [mapping.get(x.specie.symbol, x.specie.symbol) for x in s0]
    return Structure(s0.lattice, sp, s0.frac_coords)


def near_far_elements(elem: str, emb: dict, pool: list[str],
                      far_percentile: float = 100.0):
    """Chemically near and far replacements for ``elem`` in embedding space.

    ``far_percentile`` selects how far the "far" substitution is: 100 takes the
    most distant element in the pool (the most stringent construction), while a
    lower percentile picks a moderately distant one, closer to the manuscript's
    Sr->Ca (near) vs Sr->Pb (far) illustration. Any choice satisfies the
    construction's requirement that the near substitution has strictly smaller
    embedding distance.
    """
    if elem not in emb:
        return None, None, None, None
    e0 = np.asarray(emb[elem], float)
    ds = []
    for c in pool:
        if c == elem or c not in emb:
            continue
        d = float(np.linalg.norm(np.asarray(emb[c], float) - e0))
        if d > 0:
            ds.append((d, c))
    if len(ds) < 2:
        return None, None, None, None
    ds.sort()
    if far_percentile >= 100.0:
        far_i = len(ds) - 1
    else:
        far_i = min(len(ds) - 1,
                    max(1, int(round((far_percentile / 100.0) * (len(ds) - 1)))))
    return ds[0][1], ds[far_i][1], ds[0][0], ds[far_i][0]


# ─────────────────────────────────────────────────────────────────────────────
# Distance
# ─────────────────────────────────────────────────────────────────────────────
def amd_pair(structure: Structure, emb: dict, k: int,
             normalise: bool = True,
             gauss_emb: dict | None = None,
             gauss_normalise: bool = True):
    """(AMD_geom, AMD_chem_pairwise, Gaussian) for one structure.

    Two chemical channels are returned so that the pairwise-difference encoding
    (AMD_chem) can be compared against the absolute-chemistry encoding (the
    Gaussian block of E4) on exactly the same triplets.

    ``normalise=True`` matches ``xtaldist.io.site_embedding``: per-site
    embeddings are unit-normalised.  For 1-D embeddings (Pettifor) that
    maps every species to +1, making both chemical channels identically
    zero; ``normalise=False`` keeps the raw embedding distances so the
    1-D scale remains informative.

    ``gauss_emb`` optionally gives a *different* embedding dict for the
    Gaussian block (the deployed R-ext pairs a PCA-15 AMD_chem with a
    1-D Pettifor g).
    """
    def _sites(structure, emb_dict, norm):
        if norm:
            return structure_site_embeddings(structure, emb_dict)
        def _raw(site):
            vec = None
            for sp, occ in site.species.items():
                e = np.asarray(emb_dict[sp.symbol], dtype=np.float64)
                vec = occ * e if vec is None else vec + occ * e
            return vec
        return np.stack([_raw(x) for x in structure])

    site_emb = _sites(structure, emb, normalise)
    geom, chem = compute_amd_late_fusion(structure, site_emb, 0.0, k=k)
    g_emb = site_emb if gauss_emb is None else _sites(
        structure, gauss_emb, gauss_normalise)
    gauss = compute_gaussian_block(structure, g_emb,
                                   characteristic_length(structure),
                                   sigmas=DEFAULT_SIGMAS)
    return geom, chem, gauss


def _chem_block(pair, channel: str):
    """Chemical-block vector for ``channel``."""
    if channel == "pairwise":
        return pair[1]
    if channel == "gaussian":
        return pair[2]
    return np.concatenate([pair[1], pair[2]])


def d_lambda(a0, am, lam: float, channel: str = "pairwise") -> float:
    """Late-fusion distance at chemical weight lambda.

    channel="pairwise" uses AMD_chem (the paper's D_late);
    channel="gaussian" swaps in the absolute-chemistry Gaussian block;
    channel="combined" concatenates both, matching the deployed
    R-ext chemical term ||[AMD_chem; g]||_inf.
    """
    return late_fusion_distance(a0[0], _chem_block(a0, channel),
                                am[0], _chem_block(am, channel), lam)


# ─────────────────────────────────────────────────────────────────────────────
# Per-family worker
# ─────────────────────────────────────────────────────────────────────────────
def family_worker(args) -> dict:
    (fam, k, n_reps, seed, emb_name, emb_kwargs, pool, far_pct,
     normalise, gauss_spec) = args
    out = {"family_key": fam["family_key"], "prototype": fam["prototype"],
           "space_group": fam["space_group"], "anon": fam["anon"],
           "material_id": fam["record"]["material_id"], "triplets": [],
           "error": None}
    try:
        emb = load_embeddings(Embedding(emb_name), **emb_kwargs)
        gauss_emb = None
        gauss_normalise = True
        if gauss_spec is not None:
            g_name, g_kwargs, gauss_normalise = gauss_spec
            gauss_emb = load_embeddings(Embedding(g_name), **g_kwargs)
        s0 = e1.record_to_structure(fam["record"])
        out["n_sites"] = len(s0)
        out["formula"] = s0.composition.reduced_formula
        a0 = amd_pair(s0, emb, k, normalise=normalise,
                      gauss_emb=gauss_emb,
                      gauss_normalise=gauss_normalise)
        els = sorted({x.specie.symbol for x in s0})
        if not all(e in emb for e in els):
            out["error"] = "element_missing_from_embedding"
            return out

        def record(ttype, smid, sfar, meta):
            am = amd_pair(smid, emb, k, normalise=normalise,
                          gauss_emb=gauss_emb,
                          gauss_normalise=gauss_normalise)
            af = amd_pair(sfar, emb, k, normalise=normalise,
                          gauss_emb=gauss_emb,
                          gauss_normalise=gauss_normalise)
            rec = {"type": ttype, **meta,
                   "d": {}, "d_gauss": {}, "d_combined": {}}
            for lam in LAMBDAS:
                for chan, key in (("pairwise", "d"), ("gaussian", "d_gauss"),
                                  ("combined", "d_combined")):
                    dm = d_lambda(a0, am, lam, chan)
                    df = d_lambda(a0, af, lam, chan)
                    rec[key][str(lam)] = {
                        "d_mid": dm, "d_far": df,
                        "passed": bool(dm < df), "tie": bool(dm == df),
                        "margin": float(df - dm),
                    }
            out["triplets"].append(rec)

        # ---- (a) controlled distortion ----
        for rep in range(n_reps):
            rng = np.random.default_rng(seed * 1000 + rep)
            smid, sfar = distortion_variants(s0, rng)
            record("a_distortion", smid, sfar,
                   {"rep": rep, "amp_mid": AMP_MID, "amp_far": AMP_FAR})

        # ---- (b) single-site substitution / (c) double substitution ----
        rng = np.random.default_rng(seed * 1000 + 777)
        targets = els if len(els) <= n_reps else list(
            rng.choice(els, size=n_reps, replace=False))
        for elem in targets:
            near, far, dn, df_ = near_far_elements(elem, emb, pool, far_pct)
            if near is None:
                continue
            record("b_substitution",
                   substitute(s0, {elem: near}), substitute(s0, {elem: far}),
                   {"site_element": elem, "near": near, "far": far,
                    "emb_d_near": dn, "emb_d_far": df_})

            # (c): single substitution vs that same one plus a second element
            others = [e for e in els if e != elem]
            if not others:
                continue
            elem2 = others[0]
            near2, _, _, _ = near_far_elements(elem2, emb, pool, far_pct)
            if near2 is None:
                continue
            record("c_double_substitution",
                   substitute(s0, {elem: near}),
                   substitute(s0, {elem: near, elem2: near2}),
                   {"site_element": elem, "second_element": elem2,
                    "near": near, "near2": near2})
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Statistics: pass rate with family-level bootstrap CI
# ─────────────────────────────────────────────────────────────────────────────
def bootstrap_pass_rate(per_family: list[list[bool]], n_boot: int = 4000,
                        seed: int = 0):
    """Pass rate and 95% CI, resampling FAMILIES (the clustering unit)."""
    fams = [f for f in per_family if f]
    flat = [v for f in fams for v in f]
    if not flat:
        return {"n_triplets": 0, "n_families": 0}
    point = float(np.mean(flat))
    rng = np.random.default_rng(seed)
    idx = np.arange(len(fams))
    boots = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.choice(idx, size=len(idx), replace=True)
        vals = [v for i in pick for v in fams[i]]
        boots[b] = np.mean(vals) if vals else np.nan
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return {"pass_rate": point, "ci95_low": float(lo), "ci95_high": float(hi),
            "n_triplets": len(flat), "n_families": len(fams)}


def _table_for_channel(ok, key: str, n_boot: int, seed: int) -> dict:
    table = {}
    for ttype in TRIPLET_TYPES:
        table[ttype] = {}
        for lam in LAMBDAS:
            per_fam, ties = [], 0
            for r in ok:
                vals = [t[key][str(lam)]["passed"] for t in r["triplets"]
                        if t["type"] == ttype]
                ties += sum(1 for t in r["triplets"] if t["type"] == ttype
                            and t[key][str(lam)]["tie"])
                if vals:
                    per_fam.append(vals)
            st = bootstrap_pass_rate(per_fam, n_boot, seed)
            st["n_ties"] = ties
            margins = [t[key][str(lam)]["margin"] for r in ok
                       for t in r["triplets"] if t["type"] == ttype]
            st["median_margin"] = float(np.median(margins)) if margins else None
            table[ttype][str(lam)] = st
    return table


def _overall_for_channel(ok, key: str, n_boot: int, seed: int) -> dict:
    overall = {}
    for lam in LAMBDAS:
        per_fam = []
        for r in ok:
            vals = [t[key][str(lam)]["passed"] for t in r["triplets"]]
            if vals:
                per_fam.append(vals)
        overall[str(lam)] = bootstrap_pass_rate(per_fam, n_boot, seed)
    return overall


def aggregate(records, n_boot: int, seed: int) -> dict:
    ok = [r for r in records if not r.get("error")]
    return {
        # the paper's D_late (pairwise-difference chemical block)
        "by_type_and_lambda": _table_for_channel(ok, "d", n_boot, seed),
        "overall_by_lambda": _overall_for_channel(ok, "d", n_boot, seed),
        # supplementary: absolute-chemistry (Gaussian) channel instead of AMD_chem
        "gaussian_channel": {
            "by_type_and_lambda": _table_for_channel(ok, "d_gauss", n_boot, seed),
            "overall_by_lambda": _overall_for_channel(ok, "d_gauss", n_boot, seed),
        },
        # deployed R-ext chemical term: L-inf on [AMD_chem; g]
        "combined_channel": {
            "by_type_and_lambda": _table_for_channel(ok, "d_combined",
                                                     n_boot, seed),
            "overall_by_lambda": _overall_for_channel(ok, "d_combined",
                                                      n_boot, seed),
        },
        "n_families_ok": len(ok),
        "n_families_error": len(records) - len(ok),
        "n_triplets": sum(len(r["triplets"]) for r in ok),
        "errors": [{"family": r["family_key"], "error": r["error"]}
                   for r in records if r.get("error")][:40],
    }


# ─────────────────────────────────────────────────────────────────────────────
# PART 1: the six-perovskite worked example
# ─────────────────────────────────────────────────────────────────────────────
PEROVSKITES = {
    "PbTiO3-c": ("PbTiO3", "mp-19845.cif"), "PbTiO3-t": ("PbTiO3", "mp-20459.cif"),
    "PbZrO3-c": ("PbZrO3", "mp-1068577.cif"), "PbZrO3-o": ("PbZrO3", "mp-20337.cif"),
    "SrTiO3-c": ("SrTiO3", "mp-5229.cif"), "SrTiO3-t": ("SrTiO3", "mp-4651.cif"),
}
INEQUALITIES = [
    ("I", "PbTiO3-c", "SrTiO3-c", "PbTiO3-c", "PbZrO3-c",
     "A-site chemistry change vs larger B-site geometric change"),
    ("II", "SrTiO3-c", "SrTiO3-t", "PbTiO3-c", "PbTiO3-t",
     "small octahedral tilt vs large ferroelectric distortion"),
    ("III", "PbZrO3-c", "PbZrO3-o", "SrTiO3-c", "PbZrO3-o",
     "same compound closer than a cross-compound pair"),
]


def worked_example(cif_dir: Path, k: int = 50, w_chem: float = 0.5) -> dict:
    st = {}
    for tag, (sub, fn) in PEROVSKITES.items():
        p = (cif_dir / sub / fn).resolve()
        if not p.exists():
            return {"error": f"missing CIF {p}"}
        st[tag] = Structure.from_file(str(p))
    out = {"k": k, "w_chem": w_chem, "embedding": "mattervial global_mean",
           "structures": {t: {"formula": s.composition.reduced_formula,
                              "n_sites": len(s),
                              "abc": [round(x, 4) for x in s.lattice.abc]}
                          for t, s in st.items()},
           "by_fusion_mode": {}}
    for mode in (FusionMode.LATE_FUSION, FusionMode.EARLY_FUSION):
        def d(a, b):
            return calculate_distance(
                st[a], st[b], embedding=Embedding.MATTERVIAL,
                descriptor="global_mean", w_chem=w_chem, k=k, fusion_mode=mode,
                normalization=("a0" if mode is FusionMode.EARLY_FUSION else None),
            )["d_total"]
        res, npass = [], 0
        for name, a1, b1, a2, b2, why in INEQUALITIES:
            lhs, rhs = d(a1, b1), d(a2, b2)
            ok = lhs < rhs
            npass += ok
            res.append({"inequality": name, "meaning": why,
                        "lhs": f"d({a1},{b1})", "lhs_value": lhs,
                        "rhs": f"d({a2},{b2})", "rhs_value": rhs,
                        "passed": bool(ok), "margin": float(rhs - lhs)})
        out["by_fusion_mode"][mode.name] = {"inequalities": res,
                                            "n_passed": npass, "n_total": 3}
    return out


# ─────────────────────────────────────────────────────────────────────────────
# main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="E8: chemical-hierarchy statistics")
    ap.add_argument("--parquet-dir", type=Path, default=DEFAULT_PARQUET_DIR)
    ap.add_argument("--splits", nargs="+", default=["train"])
    ap.add_argument("--n-families", type=int, default=100)
    ap.add_argument("--n-reps", type=int, default=3)
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--embedding", type=str, default="mattervial",
                    help="Embedding enum name; the suffix '_raw' uses "
                         "unnormalised site embeddings (required for "
                         "meaningful 1-D channels, e.g. pettifor_raw)")
    ap.add_argument("--descriptor", type=str, default="global_mean")
    ap.add_argument("--pca-dim", type=int, default=None)
    ap.add_argument("--gm-route", choices=["net", "comp"], default="net",
                    help="gm_element_space only: structural network (net) or composition (comp) vectors")
    ap.add_argument("--gm-dim", type=int, default=8, help="gm_element_space only: 4, 8 or 12")
    ap.add_argument("--gm-centre", action="store_true", help="gm_element_space only: centred vectors")
    ap.add_argument("--nmf-dim", type=int, default=None)
    ap.add_argument("--gaussian-embedding", type=str, default=None,
                    help="separate embedding for the Gaussian block "
                         "(e.g. 'pettifor_raw' for the deployed R-ext "
                         "mix of PCA-15 AMD_chem + raw Pettifor g)")
    ap.add_argument("--max-sites", type=int, default=12)
    ap.add_argument("--far-percentile", type=float, default=100.0,
                    help="how distant the 'far' substitution is (100 = most "
                         "distant element in the pool; 75 = moderately distant)")
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=23)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--skip-worked-example", action="store_true")
    ap.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    ap.add_argument("--tag", type=str, default="")
    args = ap.parse_args()
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    # '_raw' suffix: unnormalised site embeddings for both chemical
    # channels (the production unit-normalisation collapses every 1-D
    # embedding to +1, so pettifor (normalised) is reported as the
    # degenerate reference case).
    normalise = not args.embedding.endswith("_raw")
    emb_enum_name = args.embedding.removesuffix("_raw")
    results = {"experiment": "E8_chemical_hierarchy", "config": {
        "splits": args.splits, "n_families_requested": args.n_families,
        "n_reps": args.n_reps, "k": args.k, "embedding": args.embedding,
        "descriptor": args.descriptor, "lambdas": LAMBDAS,
        "amp_mid": AMP_MID, "amp_far": AMP_FAR, "max_sites": args.max_sites,
        "n_boot": args.n_boot, "seed": args.seed,
        "far_percentile": args.far_percentile,
        "bootstrap_unit": "family (triplets within a family are correlated)",
        "ties_counted_as": "failure (the inequality is strict)",
        "normalise_site_embeddings": normalise,
        "gaussian_embedding": args.gaussian_embedding,
        "channels": ["pairwise AMD_chem", "gaussian g",
                     "combined [AMD_chem; g]"],
    }}

    # ---- PART 1 ----
    if not args.skip_worked_example:
        we = worked_example(CIF_DIR, k=args.k)
        results["worked_example"] = we
        print("=== PART 1: six-perovskite worked example "
              "(MatterVial global_mean, w_chem=0.5, k=50) ===")
        if we.get("error"):
            print("  ERROR:", we["error"])
        else:
            for mode, blk in we["by_fusion_mode"].items():
                print(f"  {mode}:")
                for r in blk["inequalities"]:
                    print(f"    {r['inequality']:4s} {r['lhs']:26s}="
                          f"{r['lhs_value']:9.4f} < {r['rhs']:26s}="
                          f"{r['rhs_value']:9.4f}  "
                          f"{'PASS' if r['passed'] else 'FAIL'}")
                print(f"    --> {blk['n_passed']}/3 pass")

    # ---- PART 2 ----
    print(f"\n=== PART 2: scaled experiment (~{args.n_families} families) ===")
    records = load_records(args.parquet_dir, args.splits)
    print(f"[E8] loaded {len(records):,} structures ({time.time()-t0:.0f}s)")
    fams = select_families(records, args.n_families, max_sites=args.max_sites,
                           seed=args.seed)
    named = sum(1 for f in fams if f["prototype"] != "unnamed")
    print(f"[E8] selected {len(fams)} families "
          f"({named} named prototypes, {len(fams)-named} additional classes)")

    # substitution pool: elements that actually occur in the dataset, so every
    # replacement is a real crystal-forming element
    from pymatgen.core.periodic_table import Element
    seen_z = set()
    for r in records[:200000]:
        seen_z.update(int(x) for x in r["atomic_numbers"])
    pool = sorted({Element.from_Z(z).symbol for z in seen_z})
    results["config"]["element_pool_size"] = len(pool)
    print(f"[E8] substitution element pool: {len(pool)} elements")

    emb_kwargs = ({"descriptor": args.descriptor}
                  if emb_enum_name.startswith("mattervial") else {})
    if emb_enum_name == "mattervial_pca" and args.pca_dim:
        emb_kwargs["pca_dim"] = args.pca_dim
    if emb_enum_name == "substitution_pca" and args.pca_dim:
        emb_kwargs["pca_dim"] = args.pca_dim
    if emb_enum_name == "gm_element_space":  # v6: learned element spaces (data/gm_element_spaces)
        emb_kwargs = {"route": args.gm_route, "dim": args.gm_dim, "centre": args.gm_centre}
    if emb_enum_name == "mattervial_nmf" and args.nmf_dim:
        emb_kwargs["nmf_dim"] = args.nmf_dim
    if emb_enum_name == "mattervial_nmf" and args.nmf_dim:
        emb_kwargs["nmf_dim"] = args.nmf_dim
    results["config"]["emb_kwargs"] = emb_kwargs
    gauss_spec = None
    if args.gaussian_embedding:
        g_norm = not args.gaussian_embedding.endswith("_raw")
        g_name = args.gaussian_embedding.removesuffix("_raw")
        g_kwargs = ({"descriptor": args.descriptor}
                    if g_name.startswith("mattervial") else {})
        gauss_spec = (g_name, g_kwargs, g_norm)
    tasks = [(f, args.k, args.n_reps, args.seed + i, emb_enum_name,
              emb_kwargs, pool, args.far_percentile, normalise,
              gauss_spec)
             for i, f in enumerate(fams)]
    t = time.time()
    if args.n_jobs == 1:
        recs = [family_worker(x) for x in tasks]
    else:
        import multiprocessing as mp
        with mp.Pool(args.n_jobs) as pool_:
            recs = pool_.map(family_worker, tasks, chunksize=1)
    print(f"[E8] built and scored triplets in {time.time()-t:.0f}s")

    agg = aggregate(recs, args.n_boot, args.seed)
    results.update(agg)
    results["families"] = [
        {kk: r[kk] for kk in ("family_key", "prototype", "space_group",
                              "material_id", "formula", "n_sites")
         if kk in r} for r in recs if not r.get("error")]
    results["per_family_triplets"] = [
        {"family_key": r["family_key"], "prototype": r["prototype"],
         "triplets": r["triplets"]} for r in recs if not r.get("error")]
    results["config"]["wall_time_s"] = round(time.time() - t0, 1)

    out = args.figures_dir / f"e8_hierarchy{args.tag}.json"
    out.write_text(json.dumps(results, indent=2))

    # ---- console summary ----
    print(f"\nfamilies scored: {agg['n_families_ok']} "
          f"(errors {agg['n_families_error']})   triplets: {agg['n_triplets']}")
    hdr = "  ".join(f"lam={l:<4g}" for l in LAMBDAS)
    print(f"\npass rate [95% CI], bootstrap over families\n"
          f"{'triplet type':24s} {hdr}")
    for ttype in TRIPLET_TYPES:
        cells = []
        for lam in LAMBDAS:
            st = agg["by_type_and_lambda"][ttype][str(lam)]
            cells.append(f"{100*st['pass_rate']:5.1f}%" if st.get("n_triplets")
                         else "   -- ")
        print(f"{ttype:24s} " + "    ".join(cells))
    cells = [f"{100*agg['overall_by_lambda'][str(l)]['pass_rate']:5.1f}%"
             for l in LAMBDAS]
    print(f"{'OVERALL':24s} " + "    ".join(cells))
    print("\nwith CIs:")
    for ttype in TRIPLET_TYPES:
        for lam in LAMBDAS:
            st = agg["by_type_and_lambda"][ttype][str(lam)]
            if not st.get("n_triplets"):
                continue
            print(f"  {ttype:24s} lam={lam:<5g} "
                  f"{100*st['pass_rate']:6.2f}% "
                  f"[{100*st['ci95_low']:6.2f}, {100*st['ci95_high']:6.2f}]  "
                  f"n={st['n_triplets']:4d} ties={st['n_ties']:4d}")

    # supplementary: absolute-chemistry channel (ties back to E4)
    gt = agg["gaussian_channel"]["by_type_and_lambda"]
    print(f"\nSUPPLEMENTARY -- chemical channel = absolute Gaussian block "
          f"instead of pairwise AMD_chem\n{'triplet type':24s} {hdr}")
    for ttype in TRIPLET_TYPES:
        cells = []
        for lam in LAMBDAS:
            st = gt[ttype][str(lam)]
            cells.append(f"{100*st['pass_rate']:5.1f}%" if st.get("n_triplets")
                         else "   -- ")
        print(f"{ttype:24s} " + "    ".join(cells))
    cells = [f"{100*agg['gaussian_channel']['overall_by_lambda'][str(l)]['pass_rate']:5.1f}%"
             for l in LAMBDAS]
    print(f"{'OVERALL':24s} " + "    ".join(cells))
    print(f"\n[E8] wrote {out}  (total {results['config']['wall_time_s']}s)")


if __name__ == "__main__":
    main()

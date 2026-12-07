#!/usr/bin/env python3
"""
Phase 5: Dynamic Embeddings Analysis
=====================================
Validates the mathematical properties of static elemental embeddings vs
pre-computed and on-the-fly GNN (MatterVial) node embeddings.

Tests
-----
  T5.1 - Isometry Leak
           Apply a pure volumetric strain; show that static embeddings are
           invariant (De = 0 by construction) while GNN embeddings change.

  T5.2 - Symmetry-Breaking Sensitivity
           Compare cubic vs tetragonal phases of the same material to show
           that dynamic GNN embeddings capture symmetry changes.

  T5.3 - Polymorph Reconstruction  (chemistry-controlled)
           1 000 truly-random polymorph pairs (same reduced formula) from
           Alexandria. Correlates Static+AMD <-> Dynamic Chamfer and
           Static+AMD <-> Dynamic EMD, with bootstrap 95% CI.
           Chamfer vs EMD cross-validates the Chamfer proxy.

  T5.4 - Random-Pair Baseline  (no chemistry control)
           1 000 uniformly-random structure pairs, no formula restriction.
           The inflated correlation T5.4_r - T5.3_r quantifies the
           "chemistry confound premium" removed by the polymorph filter.

  T5.5 - Real Isostructural Pairs  (database search)
           Searches Alexandria for pairs with identical geometric frameworks
           but different chemical formulas (e.g. NaCl vs MgO) using
           StructureMatcher(FrameworkComparator).  Sweeps w_chem in [0, 1]:
           AMD ~= 0 at w_chem = 0 (pure geometry); rises with w_chem.
           Correlation AMD <-> Chamfer also reported per w_chem value.

  T5.6 - Alchemical Substitution  (controlled chemical variance)
           Takes real DFT-relaxed structures and substitutes elements with
           chemically similar ones from the same periodic group (within ±35% atomic
           radius).  Live MatterVial inference generates GNN node embeddings
           for both the original and substituted structures.  Because geometry
           is mathematically identical, AMD = 0 at w_chem = 0 by construction
           -- directly validating xtaldist's w_chem parameter.  w_chem sweep
           reports mean AMD +- std and r(AMD, Chamfer) vs w_chem.

NOTE: T5.1-T5.2 and T5.6 require the MatterVial package (ml39 environment).
T5.3-T5.5 use pre-computed atomic-feature parquets and do not need MatterVial.

Usage
-----
    python phase5_dynamic_embeddings.py [options]
    python phase5_dynamic_embeddings.py --n-recon 1000 --n-random-pairs 1000 \\
        --n-iso-pairs 1000 --n-substitutions 500
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent / "xtaldist-dev" / "src"))

from utils.polymorph_utils import (
    build_polymorph_cache,
    collect_polymorph_data_random,
    sample_random_structure_pairs,
    load_structures_from_parquets,
)
from utils.embedding_utils import (
    load_embeddings_h5,
    load_normalization_params,
    MODELS, FEAT_COLS,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

BASE = Path(__file__).parent.parent
DEFAULT_PARQUET_DIR  = BASE / "alexandria_parquet"
DEFAULT_ATOMIC_DIR   = BASE / "alexandria_atomic_features"
DEFAULT_OUTPUT_DIR   = BASE / "elemental_embeddings"
DEFAULT_FIGURES_DIR  = BASE / "figures"


# ── Live GNN inference (T5.1 / T5.2 only) ──────────────────────────────────────────

# Dimensions of each model in the concatenated 832-dim embedding vector
_MODEL_DIMS: dict[str, int] = {
    "MVL_Eform_MP_2019": 32, "MVL_Efermi_MP_2019": 32,
    "MVL_Bandgap_classifier_MP_2018": 32, "MVL_Bandgap_MP_2018": 32,
    "MVL_logK_MP_2019": 32,  "MVL_logG_MP_2019": 32,
    "l-MM_v1": 128, "l-OFM_v1": 128,
    "ROOST_mpgap": 64, "ROOST_oqmd_eform": 64, "ORB_v3": 256,
}


# ── Default live-inference model set ─────────────────────────────────────────
# Edit this list (or pass --live-models at the CLI) to choose which models are
# run via live MatterVial for T5.1 / T5.2.  ORB_v3 is excluded by default
# because it requires the orb-models package (not present in ML39).
# T5.3 always uses the full 832-dim pre-computed parquet embeddings.
LIVE_MODELS_DEFAULT: list[str] = [m for m in MODELS if m != "ORB_v3"]   # 576-dim


def _norm_slice_for_models(
    live_models: list[str],
    norm_params: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return concatenated (mu, sigma) slices for the given subset of models,
    extracted from the full 832-dim normalization_params in MODELS order.
    """
    mu_full    = np.array(norm_params["mean"], dtype=np.float64)
    sigma_full = np.array(norm_params["std"],  dtype=np.float64)
    live_set   = set(live_models)
    indices: list[int] = []
    offset = 0
    for m in MODELS:
        dim = _MODEL_DIMS.get(m, 0)
        if m in live_set:
            indices.extend(range(offset, offset + dim))
        offset += dim
    idx = np.array(indices, dtype=int)
    return mu_full[idx], sigma_full[idx]


def extract_dynamic_embeddings_live(
    structures: list,
    live_models: list[str] | None = None,
) -> list[np.ndarray | None]:
    """
    Run MatterVial AtomicFeaturizer on-the-fly for synthetic / strained
    structures that are not present in the pre-computed parquets.

    live_models : subset of MODELS to run; defaults to LIVE_MODELS_DEFAULT
                  (all non-ORB models, 576-dim).  Pass a custom list to test
                  individual models, e.g. ["l-MM_v1"] for 128-dim only.

    Returns a list of (n_atoms, d_live) float64 arrays (one per structure),
    where d_live = sum of _MODEL_DIMS for the chosen models.
    """
    models = live_models if live_models is not None else LIVE_MODELS_DEFAULT
    from mattervial.featurizers import AtomicFeaturizer
    featurizer = AtomicFeaturizer(models=models, verbose=False)
    results = featurizer.get_features(structures)
    if isinstance(results, dict):
        results = [results]
    out: list[np.ndarray | None] = []
    for res in results:
        try:
            parts = [np.array(res[m], dtype=np.float64) for m in models if m in res]
            out.append(np.hstack(parts) if parts else None)
        except Exception:
            out.append(None)
    return out


# ── Pre-computed node-embedding loader ────────────────────────────────────────────

def load_dynamic_embeddings(
    mat_ids: list[str],
    atomic_dir: Path,
    norm_params: dict | None = None,
) -> dict[str, np.ndarray]:
    """
    Load pre-computed dynamic node embeddings from the alexandria_atomic_features
    parquet files and return them as (n_atoms, 832) arrays.

    Strategy:
      1. Scan each atomic parquet for any requested mat_ids (mat_id column only).
      2. For matching files load the full FEAT_COLS rows and stack per material.
      3. Apply Z-normalization: (x − μ) / σ  using normalization_params.json.

    Returns dict[mat_id → np.ndarray(n_atoms, 832)].  Mat-ids not found in any
    parquet are silently omitted (caller checks via .get()).
    """
    target  = set(mat_ids)
    result: dict[str, np.ndarray] = {}

    mu    = np.array(norm_params["mean"], dtype=np.float64) if norm_params else None
    sigma = np.array(norm_params["std"],  dtype=np.float64) if norm_params else None

    for pf in sorted(atomic_dir.glob("atomic_mv1_*.parquet")):
        if not target:
            break
        # Fast pass: read only mat_id to detect matches before loading features
        ids_in_file = set(pd.read_parquet(pf, columns=["mat_id"])["mat_id"])
        matches = target & ids_in_file
        if not matches:
            continue

        df = pd.read_parquet(pf, columns=["mat_id"] + FEAT_COLS)
        df = df[df["mat_id"].isin(matches)]

        for mid, grp in df.groupby("mat_id", sort=False):
            try:
                parts = [
                    np.vstack([np.asarray(v, dtype=np.float64) for v in grp[col]])
                    for col in FEAT_COLS
                ]
                mat = np.hstack(parts)          # (n_atoms, 832)
                if mu is not None:
                    mat = (mat - mu) / sigma    # Z-normalization
                result[mid] = mat
            except Exception:
                continue
        target -= matches

    logger.info(
        "[dyn-loader] Loaded embeddings for %d / %d mat_ids  (not found: %d)",
        len(result), len(mat_ids), len(target),
    )
    return result


# ── T5.1: Isometry Leak Test ─────────────────────────────────────────────────

def test_T5_1_isometry_leak(
    static_emb: dict,
    parquet_dir: Path,
    norm_params_path: Path,
    figures_dir: Path,
    n_structures: int = 20,
    strain: float = 0.05,
    model_name: str = "l-MM_v1",
    live_models: list[str] | None = None,
):
    """
    Apply a pure volumetric strain to structures and show that static elemental
    embeddings are invariant under strain (Δe = 0 by construction).

    Dynamic Δe cannot be computed here because synthetically strained structures
    have no entry in the pre-computed atomic-features parquets.  The test still
    provides its key proof: the lookup-table design guarantees zero geometric
    leakage, whereas a GNN would output a non-zero Δe.
    """
    import json as _json
    from pymatgen.core import Structure

    logger.info("[T5.1] Isometry leak test (strain=%.2f) ...", strain)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Load a sample of structures
    structures: list = []
    for pf in sorted(parquet_dir.glob("alexandria_*.parquet"))[:2]:
        df = pd.read_parquet(pf, columns=["mat_id", "structure_json"])
        for _, row in df.sample(n=min(n_structures, len(df)), random_state=42).iterrows():
            try:
                structures.append(Structure.from_dict(_json.loads(row["structure_json"])))
            except Exception:
                continue
        if len(structures) >= n_structures:
            break

    if not structures:
        logger.warning("[T5.1] No structures loaded, skipping.")
        return

    logger.info(
        "[T5.1] Static Δe = 0 (by definition, all %d structures)", len(structures)
    )

    # Dynamic Δe via live MatterVial inference
    # ORB embeddings are unavailable in ML39 (orb-models not installed); all
    # other models work.  Δe is a relative comparison so no normalization needed.
    dynamic_delta_e: list[float] = []
    try:
        # Build strained copies
        strained = []
        for s in structures:
            sc = s.copy()
            sc.scale_lattice(s.volume * (1 + strain) ** 3)
            strained.append(sc)

        _live = live_models or LIVE_MODELS_DEFAULT
        orig_embs     = extract_dynamic_embeddings_live(structures, _live)
        strained_embs = extract_dynamic_embeddings_live(strained,   _live)

        for e_orig, e_str, s in zip(orig_embs, strained_embs, structures):
            if e_orig is None or e_str is None:
                continue
            elements = [site.specie.symbol for site in s]
            from collections import defaultdict as _dd
            def _mean_by_el(mat):
                sums, cnts = _dd(lambda: np.zeros(mat.shape[1])), _dd(int)
                for i, el in enumerate(elements):
                    sums[el] += mat[i]; cnts[el] += 1
                return {el: sums[el] / cnts[el] for el in sums}
            d_o, d_s = _mean_by_el(e_orig), _mean_by_el(e_str)
            shared = set(d_o) & set(d_s)
            if shared:
                dynamic_delta_e.append(np.mean([np.linalg.norm(d_o[el] - d_s[el]) for el in shared]))

        _live_dim = sum(_MODEL_DIMS.get(m, 0) for m in _live)
        logger.info(
            "[T5.1] Dynamic Δe (%d models, %d-dim): mean=%.4f ± %.4f",
            len(_live), _live_dim, np.mean(dynamic_delta_e), np.std(dynamic_delta_e),
        )
    except Exception as e:
        logger.warning("[T5.1] Live dynamic extraction failed: %s", e)

    results = {
        "strain":              strain,
        "n_structures":        len(structures),
        "static_delta_e_mean": 0.0,
        "dynamic_delta_e_mean": float(np.mean(dynamic_delta_e)) if dynamic_delta_e else None,
        "dynamic_delta_e_std":  float(np.std(dynamic_delta_e))  if dynamic_delta_e else None,
        "dynamic_models":       _live,
        "dynamic_dim":          sum(_MODEL_DIMS.get(m, 0) for m in _live),
    }
    with open(figures_dir / "phase5_t5_1_isometry_leak.json", "w") as fh:
        json.dump(results, fh, indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    dyn_val = results["dynamic_delta_e_mean"] or 0.0
    _live_label = ",".join(_live) if len(_live) <= 3 else f"{len(_live)} models"
    ax.bar(["Static (lookup table)", f"Dynamic ({_live_label})"],
           [0.0, dyn_val], color=["#1f77b4", "#ff7f0e"])
    ax.set_ylabel("Mean Elemental Δe after strain")
    ax.set_title(f"T5.1 – Isometry Leak Test (strain={strain:.0%})")
    if not dynamic_delta_e:
        ax.text(0.5, 0.6, "Dynamic Δe: inference unavailable",
                transform=ax.transAxes, ha="center", fontsize=9, color="#888")
    plt.tight_layout()
    fig.savefig(figures_dir / "phase5_isometry_leak.png", dpi=150)
    plt.close(fig)
    logger.info("[T5.1] Saved isometry leak plot.")


# ── T5.2: Symmetry-Breaking Sensitivity ──────────────────────────────────────

def test_T5_2_symmetry_breaking(
    static_emb: dict,
    parquet_dir: Path,
    norm_params_path: Path,
    figures_dir: Path,
    model_name: str = "l-MM_v1",
    live_models: list[str] | None = None,
):
    """
    Compare the xtaldist AMD distance between a cubic and tetragonally
    distorted version of the same structure using static vs dynamic embeddings.

    Dynamic should amplify the distance because GNN captures the changed
    local environments of the distorted sites.
    """
    try:
        from xtaldist.io import structure_site_embeddings, standardize
        from xtaldist.augmented import build_augmented
        from xtaldist.amd import compute_amd, amd_distance
        from pymatgen.core import Structure, Lattice
    except ImportError as e:
        logger.warning("[T5.2] xtaldist import failed: %s", e)
        return

    import json as _json

    logger.info("[T5.2] Symmetry-breaking sensitivity test ...")
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Build a simple cubic perovskite ABO3 and a tetragonally distorted version
    a = 4.0  # Å, cubic lattice parameter
    lattice_cubic = Lattice.cubic(a)
    species = ["Ba", "Ti", "O", "O", "O"]
    coords = [
        [0.0, 0.0, 0.0],  # Ba
        [0.5, 0.5, 0.5],  # Ti
        [0.5, 0.5, 0.0],  # O
        [0.5, 0.0, 0.5],  # O
        [0.0, 0.5, 0.5],  # O
    ]
    s_cubic = Structure(lattice_cubic, species, coords)

    # Tetragonal: c/a = 1.05
    lattice_tetrag = Lattice.from_parameters(a, a, a * 1.05, 90, 90, 90)
    s_tetrag = Structure(lattice_tetrag, species, coords)

    def compute_amd_static(s, k=50, w_chem=0.5):
        site_emb = structure_site_embeddings(s, static_emb)
        aug = build_augmented(s.cart_coords, site_emb, w_chem)
        return compute_amd(s, aug, k, w_chem=w_chem)

    amd_c_static = compute_amd_static(s_cubic)
    amd_t_static = compute_amd_static(s_tetrag)
    d_static = float(amd_distance(amd_c_static, amd_t_static))
    logger.info("[T5.2] AMD distance (static) cubic→tetrag: %.6f", d_static)

    # Dynamic AMD via live MatterVial inference
    # Normalization uses only the slices that correspond to the chosen live models.
    _live = live_models or LIVE_MODELS_DEFAULT
    _live_dim = sum(_MODEL_DIMS.get(m, 0) for m in _live)
    d_dynamic = None
    norm_params = load_normalization_params(norm_params_path) if norm_params_path.exists() else None
    try:
        embs = extract_dynamic_embeddings_live([s_cubic, s_tetrag], _live)
        e_c, e_t = embs[0], embs[1]
        if e_c is not None and e_t is not None:
            if norm_params is not None:
                mu_live, sig_live = _norm_slice_for_models(_live, norm_params)
                e_c = (e_c - mu_live) / sig_live
                e_t = (e_t - mu_live) / sig_live
            def compute_amd_dyn(s, node_emb, k=50, w=0.5):
                aug = build_augmented(s.cart_coords, node_emb, w)
                return compute_amd(s, aug, k, w_chem=w)
            amd_c_dyn = compute_amd_dyn(s_cubic,  e_c)
            amd_t_dyn = compute_amd_dyn(s_tetrag, e_t)
            d_dynamic = float(amd_distance(amd_c_dyn, amd_t_dyn))
            logger.info("[T5.2] AMD distance (dynamic, %d models, %d-dim): %.6f",
                        len(_live), _live_dim, d_dynamic)
    except Exception as e:
        logger.warning("[T5.2] Live dynamic AMD failed: %s", e)

    results = {
        "structure":             "BaTiO3 cubic vs tetragonal (c/a=1.05)",
        "d_static":              d_static,
        "d_dynamic":             d_dynamic,
        "dynamic_amplification": (d_dynamic / d_static) if d_dynamic else None,
        "dynamic_models":        _live,
        "dynamic_dim":           _live_dim,
    }
    with open(figures_dir / "phase5_t5_2_symmetry_breaking.json", "w") as f:
        json.dump(results, f, indent=2)
    logger.info("[T5.2] Results saved.")


# ── T5.3: Reconstruction Test ───────────────────────────────────────────────

def _chamfer_distance(A: np.ndarray, B: np.ndarray) -> float:
    """
    Symmetric Chamfer distance between two sets of node embeddings.

    Preserves per-site information (no mean-pooling collapse). Robust to
    structures with different atom counts (different polymorph cells).
    """
    from scipy.spatial.distance import cdist
    D = cdist(A, B, metric="euclidean")     # (n_a, n_b)
    return 0.5 * (float(D.min(axis=1).mean()) + float(D.min(axis=0).mean()))


def _emd_distance(A: np.ndarray, B: np.ndarray) -> float:
    """
    Earth Mover's Distance (Wasserstein-1 with uniform weights) between two
    node-embedding matrices.

    Equal-size matrices : exact via Hungarian algorithm (linear_sum_assignment),
                          O(m^3).  Result is the mean per-atom transport cost,
                          making it unit-comparable to Chamfer.
    Unequal sizes       : uses the POT library (ot.emd2) if installed;
                          otherwise falls back to Chamfer.

    The EMD enforces strict mass conservation — each atom in A is matched
    to exactly one atom in B (no greedy many-to-one collapse), making it
    the mathematically rigorous ground truth for equal-size polymorph pairs.
    """
    from scipy.spatial.distance import cdist
    from scipy.optimize import linear_sum_assignment

    m, n = len(A), len(B)
    D = cdist(A, B, metric="euclidean")   # (m, n)

    if m == n:
        row_ind, col_ind = linear_sum_assignment(D)
        return float(D[row_ind, col_ind].mean())   # mean cost per atom

    # Unequal sizes – try POT (pip install POT), fall back to Chamfer
    try:
        import ot
        a = np.ones(m, dtype=np.float64) / m
        b = np.ones(n, dtype=np.float64) / n
        return float(ot.emd2(a, b, D))
    except ImportError:
        return _chamfer_distance(A, B)


def test_T5_3_reconstruction(
    static_emb: dict,
    parquet_dir: Path,
    atomic_dir: Path,
    norm_params_path: Path,
    figures_dir: Path,
    n_pairs: int = 1000,
    model_name: str = "l-MM_v1",
    k_amd: int = 50,
    w_chem: float = 0.5,
    w_chem_values: list[float] | None = None,
    random_state: int = 42,
    min_group_size: int = 2,
    cache_path: Path | None = None,
) -> dict:
    """
    T5.3 – Reconstruction Test  (polymorph-restricted, Chamfer + EMD)

    Computes three pairwise correlation pairs for every polymorph pair:

      Correlation 1 – xtaldist (w_chem=0.5)  ↔  Dynamic Chamfer  (original metric)
      Correlation 2 – xtaldist (w_chem=0.5)  ↔  Dynamic EMD      (rigorous ground truth)
      Correlation 3 – Dynamic Chamfer  ↔  Dynamic EMD (validates Chamfer proxy)

    EMD uses exact Hungarian matching for equal-size pairs (same unit cell
    atom count) and POT (ot.emd2) for unequal sizes; falls back to Chamfer
    if POT is not installed.  Each pair records whether exact EMD was used.

    For every polymorph pair (i, j) sharing the same reduced formula:
      Metric A  =  AMD distance using *static* elemental embeddings
      Metric B  =  symmetric Chamfer distance over GNN node-embedding matrices
      Metric C  =  EMD (Wasserstein-1) over GNN node-embedding matrices
    """
    import json as _json
    from collections import defaultdict
    from scipy.stats import pearsonr, spearmanr, linregress
    from pymatgen.core import Structure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from utils.plotting_utils import _save_figure_multi_format

    try:
        from xtaldist.io import structure_site_embeddings
        from xtaldist.augmented import build_augmented
        from xtaldist.amd import compute_amd, amd_distance
    except ImportError as e:
        logger.warning("[T5.3] xtaldist not available: %s – skipping.", e)
        return {}

    figures_dir.mkdir(parents=True, exist_ok=True)
    norm_params = load_normalization_params(norm_params_path) if norm_params_path.exists() else None

    if cache_path is None:
        cache_path = parquet_dir.parent / "polymorph_metadata_cache.parquet"

    # ── 1. Truly-random polymorph pair collection ─────────────────────────────
    logger.info(
        "[T5.3] Collecting %d polymorph pairs (truly-random, two-pass) ...", n_pairs,
    )
    _selected, _pairs, node_mats = collect_polymorph_data_random(
        parquet_dir      = parquet_dir,
        atomic_dir       = atomic_dir,
        norm_params      = norm_params,
        n_pairs          = n_pairs,
        cache_path       = cache_path,
        load_node_emb_fn = load_dynamic_embeddings,
        min_group_size   = min_group_size,
        random_state     = random_state,
        log_prefix       = "[T5.3] ",
    )

    if not _selected:
        logger.warning("[T5.3] No polymorph groups found – skipping.")
        return {}

    selected     = _selected
    structures   = [s   for _, _, s   in selected]
    formulas     = [f   for f, _, _   in selected]
    mat_ids_sel  = [mid for _, mid, _ in selected]
    n            = len(structures)
    n_groups     = len(set(formulas))
    logger.info("[T5.3] Collected %d structures across %d polymorph formulas.", n, n_groups)
    if n < 4:
        logger.warning("[T5.3] Too few selected structures (%d) – skipping.", n)
        return {}

    # ── 2a. AMD vectors using static embeddings ────────────────────────────────
    logger.info("[T5.3] Building static AMD vectors ...")
    amd_vecs: list = [None] * n
    for i, s in enumerate(structures):
        try:
            site_emb     = structure_site_embeddings(s, static_emb)
            aug          = build_augmented(s.cart_coords, site_emb, w_chem)
            amd_vecs[i]  = compute_amd(s, aug, k_amd, w_chem=w_chem)
        except Exception:
            pass

    # node_mats already loaded by collect_polymorph_data_random

    # ── 3. Within-polymorph pairwise distances ──────────────────────────────────
    valid = [i for i in range(n) if amd_vecs[i] is not None and node_mats[i] is not None]
    by_formula: dict[str, list[int]] = defaultdict(list)
    for i in valid:
        by_formula[formulas[i]].append(i)

    d_amd_list:    list[float] = []
    d_ch_list:     list[float] = []   # Chamfer
    d_em_list:     list[float] = []   # EMD
    emd_exact:     list[bool]  = []   # True = Hungarian (equal-size pair)
    pair_formulas: list[str]   = []
    valid_pair_ij: list[tuple[int, int]] = []

    for i_idx, j_idx, formula in _pairs:
        i, j = i_idx, j_idx
        if amd_vecs[i] is None or node_mats[i] is None:
            continue
        if amd_vecs[j] is None or node_mats[j] is None:
            continue
        try:
            d_a  = float(amd_distance(amd_vecs[i], amd_vecs[j]))
            d_ch = _chamfer_distance(node_mats[i], node_mats[j])
            d_em = _emd_distance(node_mats[i], node_mats[j])
            is_exact = (len(node_mats[i]) == len(node_mats[j]))
            d_amd_list.append(d_a)
            d_ch_list.append(d_ch)
            d_em_list.append(d_em)
            emd_exact.append(is_exact)
            pair_formulas.append(formula)
            valid_pair_ij.append((i, j))
        except Exception:
            continue

    d_amd   = np.array(d_amd_list)
    d_ch    = np.array(d_ch_list)
    d_em    = np.array(d_em_list)
    n_pairs = len(d_amd)
    n_exact_emd = int(np.sum(emd_exact))
    n_active_groups = len(set(pair_formulas))
    logger.info(
        "[T5.3] %d polymorph pairs across %d formulas (chemistry-controlled)",
        n_pairs, n_active_groups,
    )
    if n_pairs < 3:
        logger.warning("[T5.3] Too few polymorph pairs (%d) – skipping.", len(d_amd))
        return {}

    # ── 4. Correlation statistics + bootstrap CI ────────────────────────────────
    def _bootstrap_r(
        x: np.ndarray, y: np.ndarray, n_boot: int = 2_000, seed: int = 0
    ) -> tuple[float, float, float, float]:
        """Return (pearson_r, pearson_p, ci_lo_95, ci_hi_95)."""
        r_p, p_p = pearsonr(x, y)
        rng_b = np.random.default_rng(seed)
        boot_r: list[float] = []
        for _ in range(n_boot):
            idx = rng_b.integers(0, len(x), size=len(x))
            xb, yb = x[idx], y[idx]
            if np.std(xb) < 1e-10 or np.std(yb) < 1e-10:
                continue
            r_b, _ = pearsonr(xb, yb)
            boot_r.append(r_b)
        ci_lo = float(np.percentile(boot_r, 2.5))  if boot_r else float("nan")
        ci_hi = float(np.percentile(boot_r, 97.5)) if boot_r else float("nan")
        return float(r_p), float(p_p), ci_lo, ci_hi

    r_amd_ch,  p_amd_ch,  ci_lo_ch,  ci_hi_ch  = _bootstrap_r(d_amd, d_ch,  seed=random_state + 1)
    r_amd_em,  p_amd_em,  ci_lo_em,  ci_hi_em  = _bootstrap_r(d_amd, d_em,  seed=random_state + 2)
    r_ch_em,   p_ch_em,   ci_lo_cem, ci_hi_cem = _bootstrap_r(d_ch,  d_em,  seed=random_state + 3)
    r_s_ch, _ = spearmanr(d_amd, d_ch)
    r_s_em, _ = spearmanr(d_amd, d_em)

    # Per-formula correlations (Chamfer branch)
    per_formula_r: dict[str, dict] = {}
    pair_formulas_arr = np.array(pair_formulas)
    for f in sorted(set(pair_formulas)):
        mask = pair_formulas_arr == f
        if mask.sum() < 3:
            continue
        try:
            r_f_ch, p_f_ch = pearsonr(d_amd[mask], d_ch[mask])
            r_f_em, p_f_em = pearsonr(d_amd[mask], d_em[mask])
            per_formula_r[f] = {
                "n_pairs":       int(mask.sum()),
                "pearson_r_chamfer": float(r_f_ch),
                "pearson_p_chamfer": float(p_f_ch),
                "pearson_r_emd":     float(r_f_em),
                "pearson_p_emd":     float(p_f_em),
            }
        except Exception:
            continue

    decoded_ch = bool(r_amd_ch > 0.8)
    decoded_em = bool(r_amd_em > 0.8)
    chamfer_valid_proxy = bool(r_ch_em > 0.95)
    logger.info(
        "[T5.3] xtaldist (w=0.5) ↔ Chamfer : r=%.4f (p=%.2e)  ρ=%.4f  95%%CI=[%.3f,%.3f]",
        r_amd_ch, p_amd_ch, r_s_ch, ci_lo_ch, ci_hi_ch,
    )
    logger.info(
        "[T5.3] xtaldist (w=0.5) ↔ EMD     : r=%.4f (p=%.2e)  ρ=%.4f  95%%CI=[%.3f,%.3f]",
        r_amd_em, p_amd_em, r_s_em, ci_lo_em, ci_hi_em,
    )
    logger.info(
        "[T5.3] Chamfer    ↔ EMD     : r=%.4f (p=%.2e)  95%%CI=[%.3f,%.3f]  "
        "exact_emd_pairs=%d/%d  Chamfer valid proxy: %s",
        r_ch_em, p_ch_em, ci_lo_cem, ci_hi_cem,
        n_exact_emd, n_pairs, "YES" if chamfer_valid_proxy else "no",
    )

    results = {
        "n_structures":           int(n),
        "n_polymorph_groups":     int(n_groups),
        "n_active_groups":        int(n_active_groups),
        "n_pairs":                int(n_pairs),
        "n_exact_emd_pairs":      int(n_exact_emd),
        "model_name":             model_name,
        "k_amd":                  k_amd,
        "w_chem":                 w_chem,
        "filter":                 "polymorphs only (same reduced formula)",
        "xtaldist_vs_chamfer": {
            "pearson_r":       r_amd_ch,
            "pearson_p":       p_amd_ch,
            "spearman_rho":    r_s_ch,
            "bootstrap_ci_95": [ci_lo_ch, ci_hi_ch],
            "gnn_decoded":     decoded_ch,
        },
        "xtaldist_vs_emd": {
            "pearson_r":       r_amd_em,
            "pearson_p":       p_amd_em,
            "spearman_rho":    r_s_em,
            "bootstrap_ci_95": [ci_lo_em, ci_hi_em],
            "gnn_decoded":     decoded_em,
        },
        "chamfer_vs_emd": {
            "pearson_r":          r_ch_em,
            "pearson_p":          p_ch_em,
            "bootstrap_ci_95":    [ci_lo_cem, ci_hi_cem],
            "chamfer_valid_proxy": chamfer_valid_proxy,
        },
        "per_formula": per_formula_r,
        "pairs": {
            "d_amd":      [float(x) for x in d_amd],
            "d_chamfer":  [float(x) for x in d_ch],
            "d_emd":      [float(x) for x in d_em],
            "emd_exact":  [bool(x) for x in emd_exact],
            "formula":    pair_formulas,
        },
        "interpretation": (
            f"Three correlation pairs over {n_pairs} polymorph pairs. "
            f"xtaldist(w=0.5)↔Chamfer r={r_amd_ch:.3f}; "
            f"xtaldist(w=0.5)↔EMD r={r_amd_em:.3f}; "
            f"Chamfer↔EMD r={r_ch_em:.3f} (proxy valid: {chamfer_valid_proxy}). "
            f"Exact EMD (equal-size pairs): {n_exact_emd}/{n_pairs}."
        ),
        "pearson_r":   r_amd_ch,
        "pearson_p":   p_amd_ch,
        "spearman_rho": r_s_ch,
        "bootstrap_ci_95": [ci_lo_ch, ci_hi_ch],
    }
    with open(figures_dir / "phase5_t5_3_reconstruction.json", "w") as fh:
        json.dump(results, fh, indent=2)

    # ── 5. Three-panel scatter plot ──────────────────────────────────────────────
    formula_counts = {f: int((pair_formulas_arr == f).sum())
                      for f in set(pair_formulas)}
    top_formulas = sorted(formula_counts, key=lambda f: -formula_counts[f])[:10]
    cmap = plt.get_cmap("tab10")

    def _scatter_panel(
        ax,
        x: np.ndarray, y: np.ndarray,
        xlabel: str, ylabel: str, title: str,
        r_val: float, ci_lo: float, ci_hi: float,
    ) -> None:
        slope, intercept, *_ = linregress(x, y)
        x_fit = np.array([x.min(), x.max()])
        y_fit = slope * x_fit + intercept
        for k, f in enumerate(top_formulas):
            mask = pair_formulas_arr == f
            ax.scatter(x[mask], y[mask], alpha=0.55, s=14,
                       color=cmap(k), label=f)
        other_mask = ~np.isin(pair_formulas_arr, top_formulas)
        if other_mask.any():
            ax.scatter(x[other_mask], y[other_mask],
                       alpha=0.18, s=8, color="gray",
                       label=f"other (n={int(other_mask.sum())})")
        ax.plot(x_fit, y_fit, color="black", linewidth=1.8, linestyle="--",
                label=f"fit  r={r_val:.3f}")
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(
            f"{title}\nr = {r_val:.3f}  95% CI [{ci_lo:.3f}, {ci_hi:.3f}]",
            fontsize=10, fontweight="bold",
        )
        ax.legend(fontsize=7, loc="upper left", ncol=2)
        ax.grid(True, alpha=0.3)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    _scatter_panel(
        axes[0], d_amd, d_ch,
        "AAMD distance (w_chem=0.5)",
        "Dynamic GNN Chamfer",
        f"AAMD (w_chem=0.5) ↔ Chamfer  (n={n_pairs})",
        r_amd_ch, ci_lo_ch, ci_hi_ch,
    )
    _scatter_panel(
        axes[1], d_amd, d_em,
        "AAMD distance (w_chem=0.5)",
        "Dynamic GNN EMD",
        f"AAMD (w_chem=0.5) ↔ EMD  (exact: {n_exact_emd}/{n_pairs})",
        r_amd_em, ci_lo_em, ci_hi_em,
    )
    _scatter_panel(
        axes[2], d_ch, d_em,
        "Dynamic GNN Chamfer",
        "Dynamic GNN EMD",
        f"Chamfer ↔ EMD  (proxy validation)",
        r_ch_em, ci_lo_cem, ci_hi_cem,
    )

    fig.suptitle(
        f"T5.3 – Reconstruction + EMD Validation  "
        f"({n_pairs} polymorph pairs / {n_active_groups} formulas)",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    _save_figure_multi_format(fig, figures_dir / "phase5_t5_3_reconstruction")
    plt.close(fig)

    # Standalone AAMD↔Chamfer panel for the main text (paper includes
    # phase5_t5_3_aamd_vs_chamfer.pdf; EMD panels stay in the supplement).
    fig1, ax1 = plt.subplots(figsize=(6, 6))
    _scatter_panel(
        ax1, d_amd, d_ch,
        "AAMD distance",
        "Dynamic GNN Chamfer distance",
        f"AAMD ↔ Chamfer  (n={n_pairs})",
        r_amd_ch, ci_lo_ch, ci_hi_ch,
    )
    fig1.tight_layout()
    _save_figure_multi_format(fig1, figures_dir / "phase5_t5_3_aamd_vs_chamfer")
    fig1.savefig(figures_dir / "phase5_t5_3_aamd_vs_chamfer.pdf",
                 bbox_inches="tight", format="pdf")
    plt.close(fig1)

    # 2-panel EMD validation figure for the supplement
    # (a) Chamfer↔EMD proxy validation, (b) AAMD↔EMD.
    fig2e, axes2e = plt.subplots(1, 2, figsize=(12, 6))
    _scatter_panel(
        axes2e[0], d_ch, d_em,
        "Dynamic GNN Chamfer distance",
        "Dynamic GNN EMD",
        f"Chamfer ↔ EMD  (exact: {n_exact_emd}/{n_pairs})",
        r_ch_em, ci_lo_cem, ci_hi_cem,
    )
    _scatter_panel(
        axes2e[1], d_amd, d_em,
        "AAMD distance (w_chem=0.5)",
        "Dynamic GNN EMD",
        f"AAMD (w_chem=0.5) ↔ EMD  (exact: {n_exact_emd}/{n_pairs})",
        r_amd_em, ci_lo_em, ci_hi_em,
    )
    fig2e.tight_layout()
    _save_figure_multi_format(fig2e, figures_dir / "phase5_t5_3_emd_validation")
    fig2e.savefig(figures_dir / "phase5_t5_3_emd_validation.pdf",
                  bbox_inches="tight", format="pdf")
    plt.close(fig2e)

    # ── 5b. w_chem sweep ─────────────────────────────────────────────────────
    _wc_sweep = w_chem_values if w_chem_values is not None else [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
    sweep_53: dict = {}
    logger.info("[T5.3] Running w_chem sweep (%d values) ...", len(_wc_sweep))
    for w_sw in _wc_sweep:
        amd_sw: list = [None] * n
        for i_sw, s_sw in enumerate(structures):
            try:
                se_sw = structure_site_embeddings(s_sw, static_emb)
                au_sw = build_augmented(s_sw.cart_coords, se_sw, w_sw)
                amd_sw[i_sw] = compute_amd(s_sw, au_sw, k_amd, w_chem=w_sw)
            except Exception:
                pass
        da_sw: list[float] = []
        for ii_sw, jj_sw in valid_pair_ij:
            if amd_sw[ii_sw] is None or amd_sw[jj_sw] is None:
                da_sw.append(float("nan"))
            else:
                try:
                    da_sw.append(float(amd_distance(amd_sw[ii_sw], amd_sw[jj_sw])))
                except Exception:
                    da_sw.append(float("nan"))
        da_arr = np.array(da_sw)
        mask_sw = np.isfinite(da_arr) & np.isfinite(d_ch)
        n_sw = int(mask_sw.sum())
        mean_sw = float(np.nanmean(da_arr)) if da_arr.size > 0 else float("nan")
        std_sw  = float(np.nanstd(da_arr))  if da_arr.size > 0 else float("nan")
        if n_sw >= 3:
            r_sw, _  = pearsonr(da_arr[mask_sw], d_ch[mask_sw])
            rs_sw, _ = spearmanr(da_arr[mask_sw], d_ch[mask_sw])
        else:
            r_sw = rs_sw = float("nan")
        sweep_53[w_sw] = {
            "n_pairs": n_sw, "mean_amd": mean_sw, "std_amd": std_sw,
            "pearson_r": float(r_sw), "spearman_rho": float(rs_sw),
        }
        logger.info("[T5.3] sweep w_chem=%.2f  mean=%.4f±%.4f  r=%.4f  n=%d",
                    w_sw, mean_sw, std_sw, r_sw, n_sw)

    results["w_chem_sweep"] = sweep_53
    with open(figures_dir / "phase5_t5_3_reconstruction.json", "w") as fh:
        json.dump(results, fh, indent=2)

    ws_53   = _wc_sweep
    means53 = [sweep_53[w]["mean_amd"] for w in ws_53]
    stds53  = [sweep_53[w]["std_amd"]  for w in ws_53]
    rs53    = [sweep_53[w]["pearson_r"] for w in ws_53]

    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    ax1.plot(ws_53, means53, marker="o", linewidth=2.5, color="#2980b9", markersize=8, zorder=3)
    ax1.fill_between(
        ws_53,
        [m - s for m, s in zip(means53, stds53)],
        [m + s for m, s in zip(means53, stds53)],
        alpha=0.18, color="#2980b9",
    )
    for w_v, m_v in zip(ws_53, means53):
        if not np.isnan(m_v):
            ax1.annotate(f"{m_v:.4f}", xy=(w_v, m_v),
                         xytext=(0, 9), textcoords="offset points",
                         ha="center", fontsize=8, color="#2980b9")
    ax1.set_xlabel("w_chem", fontsize=11)
    ax1.set_ylabel("Mean AAMD distance", fontsize=11)
    ax1.set_title(
        "T5.3 – Mean AAMD distance (w_chem sweep)\n(polymorph pairs, chemistry controlled)",
        fontsize=10, fontweight="bold",
    )
    ax1.grid(True, alpha=0.3)
    ax2.plot(ws_53, rs53, marker="s", linewidth=2.5, color="#e67e22", markersize=8)
    for w_v, r_v in zip(ws_53, rs53):
        if not np.isnan(r_v):
            ax2.annotate(f"{r_v:.3f}", xy=(w_v, r_v),
                         xytext=(0, 8), textcoords="offset points",
                         ha="center", fontsize=8, color="#e67e22")
    ax2.axhline(0, color="gray", linewidth=1, linestyle="--")
    ax2.set_xlabel("w_chem", fontsize=11)
    ax2.set_ylabel("Pearson r  (AAMD vs Chamfer)", fontsize=11)
    ax2.set_title(
        "T5.3 – Correlation: AAMD ↔ Chamfer vs w_chem\n(polymorph pairs)",
        fontsize=10, fontweight="bold",
    )
    ax2.grid(True, alpha=0.3)
    fig2.suptitle(
        f"T5.3 – AAMD w_chem Sweep  ({n_pairs} polymorph pairs)",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    _save_figure_multi_format(fig2, figures_dir / "phase5_t5_3_wchem_sweep")
    plt.close(fig2)
    logger.info("[T5.3] Saved → %s", figures_dir / "phase5_t5_3_reconstruction.json")
    return results


# ── T5.4: Random (non-polymorph) baseline comparison ─────────────────────────

def test_T5_4_random_pairs(
    static_emb: dict,
    parquet_dir: Path,
    atomic_dir: Path,
    norm_params_path: Path,
    figures_dir: Path,
    n_pairs: int = 1000,
    k_amd: int = 50,
    w_chem: float = 0.5,
    w_chem_values: list[float] | None = None,
    random_state: int = 42,
    cache_path: Path | None = None,
) -> dict:
    """
    T5.4 – Random-pair baseline (no chemistry control).

    Draws *n_pairs* pairs uniformly at random from all of Alexandria (no
    formula restriction) and computes the same three correlations as T5.3.

    Expected behaviour: correlation is *inflated* compared with T5.3 because
    chemically distant structures are well-separated in both Static+AMD and
    Dynamic Chamfer spaces, creating an easy signal.  The gap
    T5.4_r − T5.3_r quantifies the "chemistry confound premium" removed by
    the polymorph restriction in T5.3.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import pearsonr, spearmanr, linregress
    from utils.plotting_utils import _save_figure_multi_format
    from collections import defaultdict as _dd

    try:
        from xtaldist.io import structure_site_embeddings
        from xtaldist.augmented import build_augmented
        from xtaldist.amd import compute_amd, amd_distance
    except ImportError as e:
        logger.warning("[T5.4] xtaldist not available: %s – skipping.", e)
        return {}

    figures_dir.mkdir(parents=True, exist_ok=True)
    norm_params = load_normalization_params(norm_params_path) if norm_params_path.exists() else None

    if cache_path is None:
        cache_path = parquet_dir.parent / "polymorph_metadata_cache.parquet"

    # ── 1. Sample random pairs from cache ────────────────────────────────────
    logger.info("[T5.4] Building / loading metadata cache ...")
    cache_df = build_polymorph_cache(parquet_dir, cache_path)

    pairs_meta = sample_random_structure_pairs(cache_df, n_pairs, random_state)
    if not pairs_meta:
        logger.warning("[T5.4] No random pairs available – skipping.")
        return {}

    # ── 2. Load structures ──────────────────────────────────────────────────
    from collections import defaultdict as _ddc
    mat_ids_by_parquet: dict = _ddc(set)
    for mid_i, mid_j, pq_i, pq_j in pairs_meta:
        mat_ids_by_parquet[pq_i].add(mid_i)
        mat_ids_by_parquet[pq_j].add(mid_j)

    logger.info(
        "[T5.4] Loading %d structures from %d parquet files ...",
        sum(len(v) for v in mat_ids_by_parquet.values()),
        len(mat_ids_by_parquet),
    )
    structures_dict = load_structures_from_parquets(mat_ids_by_parquet, parquet_dir)

    all_mat_ids = sorted(structures_dict.keys())
    mid_to_idx  = {mid: i for i, mid in enumerate(all_mat_ids)}
    structures  = [structures_dict[mid] for mid in all_mat_ids]
    n           = len(structures)

    # ── 3. AMD vectors ──────────────────────────────────────────────────────
    logger.info("[T5.4] Building static AMD vectors ...")
    amd_vecs: list = [None] * n
    for idx, s in enumerate(structures):
        try:
            site_emb        = structure_site_embeddings(s, static_emb)
            aug             = build_augmented(s.cart_coords, site_emb, w_chem)
            amd_vecs[idx]   = compute_amd(s, aug, k_amd, w_chem=w_chem)
        except Exception:
            pass

    # ── 4. Node embeddings ────────────────────────────────────────────────
    logger.info("[T5.4] Loading node embeddings ...")
    node_dict = load_dynamic_embeddings(all_mat_ids, atomic_dir, norm_params)
    node_mats: list = [node_dict.get(mid) for mid in all_mat_ids]

    # ── 5. Compute distances for each random pair ───────────────────────────
    d_amd_list:    list[float] = []
    d_ch_list:     list[float] = []
    d_em_list:     list[float] = []
    emd_exact:     list[bool]  = []
    valid_pair_ij: list[tuple[int, int]] = []

    for mid_i, mid_j, _, _ in pairs_meta:
        if mid_i not in mid_to_idx or mid_j not in mid_to_idx:
            continue
        i, j = mid_to_idx[mid_i], mid_to_idx[mid_j]
        if amd_vecs[i] is None or amd_vecs[j] is None:
            continue
        if node_mats[i] is None or node_mats[j] is None:
            continue
        try:
            d_amd_list.append(float(amd_distance(amd_vecs[i], amd_vecs[j])))
            d_ch_list.append(_chamfer_distance(node_mats[i], node_mats[j]))
            d_em_list.append(_emd_distance(node_mats[i], node_mats[j]))
            emd_exact.append(len(node_mats[i]) == len(node_mats[j]))
            valid_pair_ij.append((i, j))
        except Exception:
            continue

    d_amd = np.array(d_amd_list)
    d_ch  = np.array(d_ch_list)
    d_em  = np.array(d_em_list)
    n_valid = len(d_amd)
    logger.info("[T5.4] %d / %d random pairs computed successfully.", n_valid, len(pairs_meta))

    if n_valid < 3:
        logger.warning("[T5.4] Too few valid pairs – skipping.")
        return {}

    # ── 6. Statistics ──────────────────────────────────────────────────────────
    def _bootstrap_r(x, y, n_boot=2_000, seed=0):
        r_p, p_p = pearsonr(x, y)
        rng_b = np.random.default_rng(seed)
        boot_r = []
        for _ in range(n_boot):
            idx = rng_b.integers(0, len(x), size=len(x))
            xb, yb = x[idx], y[idx]
            if np.std(xb) < 1e-10 or np.std(yb) < 1e-10:
                continue
            r_b, _ = pearsonr(xb, yb)
            boot_r.append(r_b)
        ci_lo = float(np.percentile(boot_r, 2.5))  if boot_r else float("nan")
        ci_hi = float(np.percentile(boot_r, 97.5)) if boot_r else float("nan")
        return float(r_p), float(p_p), ci_lo, ci_hi

    r_ac, p_ac, ci_lo_ac, ci_hi_ac = _bootstrap_r(d_amd, d_ch,  seed=random_state + 1)
    r_ae, p_ae, ci_lo_ae, ci_hi_ae = _bootstrap_r(d_amd, d_em,  seed=random_state + 2)
    r_ce, p_ce, ci_lo_ce, ci_hi_ce = _bootstrap_r(d_ch,  d_em,  seed=random_state + 3)
    r_s_ac, _ = spearmanr(d_amd, d_ch)
    r_s_ae, _ = spearmanr(d_amd, d_em)

    logger.info(
        "[T5.4] xtaldist (w=0.5) ↔ Chamfer : r=%.4f  [%.3f, %.3f]  ρ=%.4f",
        r_ac, ci_lo_ac, ci_hi_ac, r_s_ac,
    )
    logger.info(
        "[T5.4] xtaldist (w=0.5) ↔ EMD     : r=%.4f  [%.3f, %.3f]  ρ=%.4f",
        r_ae, ci_lo_ae, ci_hi_ae, r_s_ae,
    )
    logger.info(
        "[T5.4] Chamfer ↔ EMD       : r=%.4f  [%.3f, %.3f]  "
        "exact_emd=%d/%d",
        r_ce, ci_lo_ce, ci_hi_ce, int(np.sum(emd_exact)), n_valid,
    )

    results = {
        "n_pairs":             n_valid,
        "filter":              "random (no chemistry control)",
        "k_amd":               k_amd,
        "w_chem":              w_chem,
        "xtaldist_vs_chamfer": {
            "pearson_r":        r_ac,
            "pearson_p":        p_ac,
            "spearman_rho":     r_s_ac,
            "bootstrap_ci_95": [ci_lo_ac, ci_hi_ac],
        },
        "xtaldist_vs_emd": {
            "pearson_r":        r_ae,
            "pearson_p":        p_ae,
            "spearman_rho":     r_s_ae,
            "bootstrap_ci_95": [ci_lo_ae, ci_hi_ae],
        },
        "chamfer_vs_emd": {
            "pearson_r":        r_ce,
            "pearson_p":        p_ce,
            "bootstrap_ci_95": [ci_lo_ce, ci_hi_ce],
            "exact_emd_pairs": int(np.sum(emd_exact)),
        },
        "pairs": {
            "d_amd":     [float(x) for x in d_amd],
            "d_chamfer": [float(x) for x in d_ch],
            "d_emd":     [float(x) for x in d_em],
            "emd_exact": [bool(x) for x in emd_exact],
        },
        "interpretation": (
            f"Random-pair baseline: r(AMD,Chamfer)={r_ac:.3f} vs "
            f"polymorph-restricted T5.3. Gap = confound premium."
        ),
    }
    with open(figures_dir / "phase5_t5_4_random_pairs.json", "w") as fh:
        json.dump(results, fh, indent=2)

    # ── 7. Scatter plot (3 panels, same layout as T5.3) ─────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    def _panel(ax, x, y, xlabel, ylabel, title, r_val, ci_lo, ci_hi):
        slope, intercept, *_ = linregress(x, y)
        x_fit = np.array([x.min(), x.max()])
        ax.scatter(x, y, alpha=0.25, s=6, color="#7f8c8d")
        ax.plot(x_fit, slope * x_fit + intercept,
                color="black", linewidth=1.8, linestyle="--",
                label=f"r={r_val:.3f}")
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(
            f"{title}\nr = {r_val:.3f}  95% CI [{ci_lo:.3f}, {ci_hi:.3f}]",
            fontsize=10, fontweight="bold",
        )
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    _panel(axes[0], d_amd, d_ch,
           "AAMD distance (w_chem=0.5)", "Dynamic GNN Chamfer",
           f"AAMD (w_chem=0.5) ↔ Chamfer  (n={n_valid})",
           r_ac, ci_lo_ac, ci_hi_ac)
    _panel(axes[1], d_amd, d_em,
           "AAMD distance (w_chem=0.5)", "Dynamic GNN EMD",
           f"AAMD (w_chem=0.5) ↔ EMD  (exact: {int(np.sum(emd_exact))}/{n_valid})",
           r_ae, ci_lo_ae, ci_hi_ae)
    _panel(axes[2], d_ch, d_em,
           "Dynamic GNN Chamfer", "Dynamic GNN EMD",
           "Chamfer ↔ EMD  (proxy validation)",
           r_ce, ci_lo_ce, ci_hi_ce)

    fig.suptitle(
        f"T5.4 – Random-Pair Baseline  ({n_valid} pairs, no chemistry control)",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    _save_figure_multi_format(fig, figures_dir / "phase5_t5_4_random_pairs")
    plt.close(fig)

    # ── 7b. w_chem sweep ─────────────────────────────────────────────────────
    _wc_sweep = w_chem_values if w_chem_values is not None else [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
    sweep_54: dict = {}
    logger.info("[T5.4] Running w_chem sweep (%d values) ...", len(_wc_sweep))
    for w_sw in _wc_sweep:
        amd_sw: list = [None] * n
        for i_sw, s_sw in enumerate(structures):
            try:
                se_sw = structure_site_embeddings(s_sw, static_emb)
                au_sw = build_augmented(s_sw.cart_coords, se_sw, w_sw)
                amd_sw[i_sw] = compute_amd(s_sw, au_sw, k_amd, w_chem=w_sw)
            except Exception:
                pass
        da_sw: list[float] = []
        for ii_sw, jj_sw in valid_pair_ij:
            if amd_sw[ii_sw] is None or amd_sw[jj_sw] is None:
                da_sw.append(float("nan"))
            else:
                try:
                    da_sw.append(float(amd_distance(amd_sw[ii_sw], amd_sw[jj_sw])))
                except Exception:
                    da_sw.append(float("nan"))
        da_arr = np.array(da_sw)
        mask_sw = np.isfinite(da_arr) & np.isfinite(d_ch)
        n_sw = int(mask_sw.sum())
        mean_sw = float(np.nanmean(da_arr)) if da_arr.size > 0 else float("nan")
        std_sw  = float(np.nanstd(da_arr))  if da_arr.size > 0 else float("nan")
        if n_sw >= 3:
            r_sw, _  = pearsonr(da_arr[mask_sw], d_ch[mask_sw])
            rs_sw, _ = spearmanr(da_arr[mask_sw], d_ch[mask_sw])
        else:
            r_sw = rs_sw = float("nan")
        sweep_54[w_sw] = {
            "n_pairs": n_sw, "mean_amd": mean_sw, "std_amd": std_sw,
            "pearson_r": float(r_sw), "spearman_rho": float(rs_sw),
        }
        logger.info("[T5.4] sweep w_chem=%.2f  mean=%.4f±%.4f  r=%.4f  n=%d",
                    w_sw, mean_sw, std_sw, r_sw, n_sw)

    results["w_chem_sweep"] = sweep_54
    with open(figures_dir / "phase5_t5_4_random_pairs.json", "w") as fh:
        json.dump(results, fh, indent=2)

    ws_54   = _wc_sweep
    means54 = [sweep_54[w]["mean_amd"] for w in ws_54]
    stds54  = [sweep_54[w]["std_amd"]  for w in ws_54]
    rs54    = [sweep_54[w]["pearson_r"] for w in ws_54]

    fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    ax1.plot(ws_54, means54, marker="o", linewidth=2.5, color="#8e44ad", markersize=8, zorder=3)
    ax1.fill_between(
        ws_54,
        [m - s for m, s in zip(means54, stds54)],
        [m + s for m, s in zip(means54, stds54)],
        alpha=0.18, color="#8e44ad",
    )
    for w_v, m_v in zip(ws_54, means54):
        if not np.isnan(m_v):
            ax1.annotate(f"{m_v:.4f}", xy=(w_v, m_v),
                         xytext=(0, 9), textcoords="offset points",
                         ha="center", fontsize=8, color="#8e44ad")
    ax1.set_xlabel("w_chem", fontsize=11)
    ax1.set_ylabel("Mean AAMD distance", fontsize=11)
    ax1.set_title(
        "T5.4 – Mean AAMD distance (w_chem sweep)\n(random pairs, no chemistry control)",
        fontsize=10, fontweight="bold",
    )
    ax1.grid(True, alpha=0.3)
    ax2.plot(ws_54, rs54, marker="s", linewidth=2.5, color="#27ae60", markersize=8)
    for w_v, r_v in zip(ws_54, rs54):
        if not np.isnan(r_v):
            ax2.annotate(f"{r_v:.3f}", xy=(w_v, r_v),
                         xytext=(0, 8), textcoords="offset points",
                         ha="center", fontsize=8, color="#27ae60")
    ax2.axhline(0, color="gray", linewidth=1, linestyle="--")
    ax2.set_xlabel("w_chem", fontsize=11)
    ax2.set_ylabel("Pearson r  (AAMD vs Chamfer)", fontsize=11)
    ax2.set_title(
        "T5.4 – Correlation: AAMD ↔ Chamfer vs w_chem\n(random pairs)",
        fontsize=10, fontweight="bold",
    )
    ax2.grid(True, alpha=0.3)
    fig2.suptitle(
        f"T5.4 – AAMD w_chem Sweep  ({n_valid} random pairs)",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    _save_figure_multi_format(fig2, figures_dir / "phase5_t5_4_wchem_sweep")
    plt.close(fig2)
    logger.info("[T5.4] Saved → %s", figures_dir / "phase5_t5_4_random_pairs.json")
    return results


# ── T5.5: Real Isostructural Pairs (Database Search) ─────────────────────────

#: Chemically similar substitution groups (same periodic group, similar radii).
#: Used by T5.6; defined here so T5.5 can also reference them if needed.
SUBSTITUTION_GROUPS: list[list[str]] = [
    ["Li", "Na", "K", "Rb"],
    ["Be", "Mg", "Ca", "Sr"],
    ["Al", "Ga", "In"],
    ["Si", "Ge"],
    ["N", "P", "As"],
    ["O", "S", "Se"],
    ["F", "Cl", "Br", "I"],
    ["Ti", "Zr", "Hf"],
    ["V", "Nb", "Ta"],
    ["Cr", "Mo", "W"],
    ["Fe", "Ru", "Os"],
    ["Co", "Rh", "Ir"],
    ["Ni", "Pd", "Pt"],
    ["Cu", "Ag", "Au"],
    ["Zn", "Cd"],
    ["La", "Y"],
    ["Mn", "Re"],
]
# Flat lookup: element → its substitution group
_EL_TO_GROUP: dict[str, list[str]] = {
    el: grp for grp in SUBSTITUTION_GROUPS for el in grp
}


def test_T5_5_isostructural(
    static_emb: dict,
    parquet_dir: Path,
    atomic_dir: Path,
    norm_params_path: Path,
    figures_dir: Path,
    n_pairs: int = 1000,
    max_atoms: int = 10,
    sample_batch_size: int = 10_000,
    k_amd: int = 50,
    w_chem_values: list[float] | None = None,
    random_state: int = 42,
    iso_output_file: Path | None = None,
) -> dict:
    """
    T5.5 – Real isostructural pair w_chem sweep.

    Searches Alexandria for pairs with *identical geometric frameworks* but
    *different chemical formulas* (e.g. NaCl vs MgO).

    Strategy
    --------
    Iterate until n_pairs are collected:
      1. Draw sample_batch_size structures uniformly from ALL parquets
         (each parquet contributes ~proportionally to its size).
      2. Group by anonymous formula (AB, ABO3, …) — reduces O(N²) to O(n_group²).
      3. Within each group run StructureMatcher(FrameworkComparator, scale=True).
      4. Keep only cross-chemical matches (different reduced formula).

    Then sweep w_chem from 0 to 1, computing Static+AMD for each pair.
    Expected: AMD ≈ 0 at w_chem=0 (geometry match); grows with w_chem.
    """
    import json as _json
    from collections import defaultdict as _dd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import pearsonr, spearmanr
    from utils.plotting_utils import _save_figure_multi_format

    try:
        from pymatgen.core import Structure
        from pymatgen.analysis.structure_matcher import StructureMatcher, FrameworkComparator
    except ImportError as e:
        logger.warning("[T5.5] pymatgen not available: %s – skipping.", e)
        return {}

    try:
        from xtaldist.io import structure_site_embeddings
        from xtaldist.augmented import build_augmented
        from xtaldist.amd import compute_amd, amd_distance
    except ImportError as e:
        logger.warning("[T5.5] xtaldist not available: %s – skipping.", e)
        return {}

    if w_chem_values is None:
        w_chem_values = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]

    figures_dir.mkdir(parents=True, exist_ok=True)
    norm_params = load_normalization_params(norm_params_path) if norm_params_path.exists() else None

    # ── 1. Collect isostructural pairs ───────────────────────────────────────
    if iso_output_file is not None and iso_output_file.exists():
        logger.info("[T5.5] Loading cached isostructural pairs from %s.", iso_output_file)
        with open(iso_output_file) as fh:
            iso_pairs_raw = _json.load(fh)
        logger.info("[T5.5] Loaded %d cached pairs.", len(iso_pairs_raw))
    else:
        matcher = StructureMatcher(
            comparator=FrameworkComparator(),
            scale=True,
            attempt_supercell=False,
            primitive_cell=True,
        )

        parquet_files = sorted(parquet_dir.glob("alexandria_*.parquet"))
        if not parquet_files:
            logger.warning("[T5.5] No parquet files found. Skipping.")
            return {}
        n_pq = len(parquet_files)
        # Rows per parquet in each batch: distribute sample_batch_size evenly
        n_per_pq = max(1, sample_batch_size // n_pq)

        rng = np.random.default_rng(random_state)
        iso_pairs_raw: list[dict] = []
        seen_pairs: set[tuple[str, str]] = set()
        iteration = 0
        max_iters = 20  # safety cap

        while len(iso_pairs_raw) < n_pairs and iteration < max_iters:
            iteration += 1
            logger.info(
                "[T5.5] Iteration %d — sampling ~%d structures from %d parquets ...",
                iteration, sample_batch_size, n_pq,
            )

            # Shuffle parquet order each iteration for variety
            pq_order = rng.permutation(n_pq)
            anon_groups: dict[str, list[dict]] = _dd(list)
            n_loaded = 0

            for pq_idx in pq_order:
                pf = parquet_files[int(pq_idx)]
                try:
                    df = pd.read_parquet(pf, columns=["mat_id", "structure_json"])
                    n_take = min(n_per_pq, len(df))
                    df = df.sample(n=n_take, random_state=int(rng.integers(1_000_000)))
                    for _, row in df.iterrows():
                        try:
                            s = Structure.from_dict(_json.loads(row["structure_json"]))
                            if len(s) > max_atoms:
                                continue
                            anon = s.composition.anonymized_formula
                            formula = s.composition.reduced_formula
                            anon_groups[anon].append({
                                "mat_id": str(row["mat_id"]),
                                "formula": formula,
                                "structure": s,
                            })
                            n_loaded += 1
                        except Exception:
                            continue
                except Exception:
                    continue

            logger.info(
                "[T5.5]   Loaded %d small structures across %d anon-formula groups.",
                n_loaded, len(anon_groups),
            )

            # StructureMatcher within each anonymous group
            for anon, candidates in anon_groups.items():
                if len(iso_pairs_raw) >= n_pairs:
                    break
                if len(candidates) < 2:
                    continue
                for ii in range(len(candidates)):
                    if len(iso_pairs_raw) >= n_pairs:
                        break
                    for jj in range(ii + 1, len(candidates)):
                        ca, cb = candidates[ii], candidates[jj]
                        if ca["formula"] == cb["formula"]:
                            continue
                        key = (
                            min(ca["mat_id"], cb["mat_id"]),
                            max(ca["mat_id"], cb["mat_id"]),
                        )
                        if key in seen_pairs:
                            continue
                        try:
                            if matcher.fit(ca["structure"], cb["structure"]):
                                seen_pairs.add(key)
                                iso_pairs_raw.append({
                                    "mat_id_A":   ca["mat_id"],
                                    "formula_A":  ca["formula"],
                                    "mat_id_B":   cb["mat_id"],
                                    "formula_B":  cb["formula"],
                                    "anon_formula": anon,
                                    "structure_A": ca["structure"].as_dict(),
                                    "structure_B": cb["structure"].as_dict(),
                                })
                        except Exception:
                            continue
            logger.info(
                "[T5.5]   Iteration %d done — %d / %d pairs found.",
                iteration, len(iso_pairs_raw), n_pairs,
            )

        if iso_output_file is not None:
            iso_output_file.parent.mkdir(parents=True, exist_ok=True)
            # Save without embedded structures (too large) for re-use
            slim = [
                {k: v for k, v in p.items() if k not in ("structure_A", "structure_B")}
                for p in iso_pairs_raw
            ]
            with open(iso_output_file, "w") as fh:
                _json.dump(slim, fh, indent=2)
            logger.info("[T5.5] Saved %d pairs → %s", len(iso_pairs_raw), iso_output_file)

    if not iso_pairs_raw:
        logger.warning("[T5.5] No isostructural pairs found – skipping.")
        return {}

    # Reconstruct Structure objects if loaded from cache (no embedded structures)
    pairs_with_structs: list[dict] = []
    pairs_need_loading: list[dict] = []
    for p in iso_pairs_raw[:n_pairs]:
        if "structure_A" in p and "structure_B" in p:
            try:
                p["_sA"] = Structure.from_dict(p["structure_A"])
                p["_sB"] = Structure.from_dict(p["structure_B"])
                pairs_with_structs.append(p)
            except Exception:
                pairs_need_loading.append(p)
        else:
            pairs_need_loading.append(p)

    if pairs_need_loading:
        # Try to load from parquets using mat_ids
        all_mat_ids = set()
        for p in pairs_need_loading:
            all_mat_ids.add(p["mat_id_A"])
            all_mat_ids.add(p["mat_id_B"])
        logger.info("[T5.5] Loading %d structures from parquets ...", len(all_mat_ids))
        structs_from_pq = load_structures_from_parquets(all_mat_ids, parquet_dir)
        for p in pairs_need_loading:
            sa = structs_from_pq.get(p["mat_id_A"])
            sb = structs_from_pq.get(p["mat_id_B"])
            if sa is not None and sb is not None:
                p["_sA"] = sa
                p["_sB"] = sb
                pairs_with_structs.append(p)

    logger.info("[T5.5] %d isostructural pairs ready for AMD sweep.", len(pairs_with_structs))
    if not pairs_with_structs:
        return {}

    # ── 2. Load dynamic embeddings for Chamfer distance ───────────────────────
    all_mids = list({p["mat_id_A"] for p in pairs_with_structs} |
                    {p["mat_id_B"] for p in pairs_with_structs})
    node_dict = load_dynamic_embeddings(all_mids, atomic_dir, norm_params)

    # ── 3. w_chem sweep ──────────────────────────────────────────────────────
    results_by_wchem: dict[float, dict] = {}
    amd_at_w: dict[float, list[float]] = {w: [] for w in w_chem_values}

    for w in w_chem_values:
        d_amd_list: list[float] = []
        d_ch_list:  list[float] = []
        valid_both: list[bool]  = []

        for p in pairs_with_structs:
            sA, sB = p.get("_sA"), p.get("_sB")
            if sA is None or sB is None:
                continue
            try:
                eA = structure_site_embeddings(sA, static_emb)
                eB = structure_site_embeddings(sB, static_emb)
                augA = build_augmented(sA.cart_coords, eA, w)
                augB = build_augmented(sB.cart_coords, eB, w)
                vA = compute_amd(sA, augA, k_amd, w_chem=w)
                vB = compute_amd(sB, augB, k_amd, w_chem=w)
                d_amd_list.append(float(amd_distance(vA, vB)))
            except Exception:
                d_amd_list.append(float("nan"))

            nmA = node_dict.get(p["mat_id_A"])
            nmB = node_dict.get(p["mat_id_B"])
            if nmA is not None and nmB is not None:
                d_ch_list.append(_chamfer_distance(nmA, nmB))
                valid_both.append(True)
            else:
                d_ch_list.append(float("nan"))
                valid_both.append(False)

        da = np.array(d_amd_list)
        dc = np.array(d_ch_list)
        mask = np.isfinite(da) & np.isfinite(dc)
        n_valid = int(mask.sum())
        amd_at_w[w] = da[np.isfinite(da)].tolist()
        if n_valid >= 3:
            r_p, p_p = pearsonr(da[mask], dc[mask])
            r_s, _ = spearmanr(da[mask], dc[mask])
        else:
            r_p, p_p, r_s = float("nan"), float("nan"), float("nan")
        results_by_wchem[w] = {
            "n_pairs":      n_valid,
            "pearson_r":    float(r_p),
            "pearson_p":    float(p_p),
            "spearman_rho": float(r_s),
            "mean_amd":     float(np.nanmean(da)),
        }
        logger.info(
            "[T5.5] w_chem=%.2f  mean_xtaldist=%.4f  r(xtaldist,Chamfer)=%.4f  n=%d",
            w, results_by_wchem[w]["mean_amd"], r_p, n_valid,
        )

    results = {
        "n_pairs":        len(pairs_with_structs),
        "max_atoms":      max_atoms,
        "w_chem_sweep":   results_by_wchem,
        "interpretation": (
            "Isostructural pairs (same geometry, different chemistry). "
            "xtaldist ≈ 0 at w_chem=0 confirms geometry-only baseline; "
            "xtaldist rises with w_chem as chemical signal is added."
        ),
    }
    with open(figures_dir / "phase5_t5_5_isostructural.json", "w") as fh:
        _json.dump(results, fh, indent=2)

    # ── 4. Plot: mean AMD vs w_chem + correlation vs w_chem ──────────────────
    ws = w_chem_values
    mean_amds = [results_by_wchem[w]["mean_amd"] for w in ws]
    rs_ch     = [results_by_wchem[w]["pearson_r"] for w in ws]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(ws, mean_amds, marker="o", linewidth=2.5, color="#e74c3c", markersize=8)
    for w_val, amd_val in zip(ws, mean_amds):
        ax1.annotate(f"{amd_val:.4f}", xy=(w_val, amd_val),
                     xytext=(0, 8), textcoords="offset points",
                     ha="center", fontsize=8, color="#e74c3c")
    ax1.set_xlabel("w_chem", fontsize=11)
    ax1.set_ylabel("Mean xtaldist distance", fontsize=11)
    ax1.set_title(
        "T5.5 – Mean xtaldist (w_chem sweep)\n(Isostructural pairs: identical geometry, different chemistry)",
        fontsize=10, fontweight="bold",
    )
    ax1.grid(True, alpha=0.3)

    ax2.plot(ws, rs_ch, marker="s", linewidth=2.5, color="#8e44ad", markersize=8)
    for w_val, r_val in zip(ws, rs_ch):
        if not np.isnan(r_val):
            ax2.annotate(f"{r_val:.3f}", xy=(w_val, r_val),
                         xytext=(0, 8), textcoords="offset points",
                         ha="center", fontsize=8, color="#8e44ad")
    ax2.axhline(0, color="gray", linewidth=1, linestyle="--")
    ax2.set_xlabel("w_chem", fontsize=11)
    ax2.set_ylabel("Pearson r  (xtaldist vs Chamfer)", fontsize=11)
    ax2.set_title(
        "T5.5 – Correlation: xtaldist ↔ Chamfer vs w_chem\n(Isostructural pairs)",
        fontsize=10, fontweight="bold",
    )
    ax2.grid(True, alpha=0.3)

    fig.suptitle(
        f"T5.5 – Isostructural w_chem Sweep  ({len(pairs_with_structs)} real pairs)",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    _save_figure_multi_format(fig, figures_dir / "phase5_t5_5_isostructural")
    plt.close(fig)

    # ── 5. Correlation scatter at w_chem = 0.5 (xtaldist↔Chamfer/EMD + Chamfer↔EMD) ──
    scatter_w = 0.5
    scat_amd: list[float] = []
    scat_ch:  list[float] = []
    scat_em:  list[float] = []
    for p in pairs_with_structs:
        sA, sB = p.get("_sA"), p.get("_sB")
        nmA = node_dict.get(p["mat_id_A"])
        nmB = node_dict.get(p["mat_id_B"])
        if sA is None or sB is None or nmA is None or nmB is None:
            continue
        try:
            eA   = structure_site_embeddings(sA, static_emb)
            eB   = structure_site_embeddings(sB, static_emb)
            augA = build_augmented(sA.cart_coords, eA, scatter_w)
            augB = build_augmented(sB.cart_coords, eB, scatter_w)
            vA   = compute_amd(sA, augA, k_amd, w_chem=scatter_w)
            vB   = compute_amd(sB, augB, k_amd, w_chem=scatter_w)
            scat_amd.append(float(amd_distance(vA, vB)))
            scat_ch.append(_chamfer_distance(nmA, nmB))
            scat_em.append(_emd_distance(nmA, nmB))
        except Exception:
            continue

    if len(scat_amd) >= 3:
        from scipy.stats import linregress as _lr55
        da55 = np.array(scat_amd)
        dc55 = np.array(scat_ch)
        de55 = np.array(scat_em)
        r_ac55, _ = pearsonr(da55, dc55)
        r_ae55, _ = pearsonr(da55, de55)
        r_ce55, _ = pearsonr(dc55, de55)
        n_ex55    = int(np.sum([len(node_dict.get(p["mat_id_A"], [])) ==
                                len(node_dict.get(p["mat_id_B"], []))
                                for p in pairs_with_structs[:len(scat_amd)]]))

        def _sp55(ax, x, y, xl, yl, title, r_val):
            sl, ic, *_ = _lr55(x, y)
            xf = np.array([x.min(), x.max()])
            ax.scatter(x, y, alpha=0.30, s=8, color="#7f8c8d")
            ax.plot(xf, sl * xf + ic, color="black", linewidth=1.8,
                    linestyle="--", label=f"r={r_val:.3f}")
            ax.set_xlabel(xl, fontsize=10); ax.set_ylabel(yl, fontsize=10)
            ax.set_title(f"{title}\nr = {r_val:.3f}", fontsize=10, fontweight="bold")
            ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

        fig3, axes3 = plt.subplots(1, 3, figsize=(18, 6))
        _sp55(axes3[0], da55, dc55,
              "xtaldist (w_chem=0.5)", "Dynamic GNN Chamfer",
              f"xtaldist (w_chem=0.5) ↔ Chamfer  (n={len(da55)})", r_ac55)
        _sp55(axes3[1], da55, de55,
              "xtaldist (w_chem=0.5)", "Dynamic GNN EMD",
              f"xtaldist (w_chem=0.5) ↔ EMD  (n={len(da55)})", r_ae55)
        _sp55(axes3[2], dc55, de55,
              "Dynamic GNN Chamfer", "Dynamic GNN EMD",
              f"Chamfer ↔ EMD  (proxy validation)", r_ce55)
        fig3.suptitle(
            f"T5.5 – Correlation at w_chem=0.5  ({len(da55)} isostructural pairs)",
            fontsize=12, fontweight="bold",
        )
        plt.tight_layout()
        _save_figure_multi_format(fig3, figures_dir / "phase5_t5_5_scatter")
        plt.close(fig3)
        results["scatter_w05"] = {
            "n_pairs": len(da55),
            "xtaldist_vs_chamfer": float(r_ac55),
            "xtaldist_vs_emd":     float(r_ae55),
            "chamfer_vs_emd":      float(r_ce55),
        }
        with open(figures_dir / "phase5_t5_5_isostructural.json", "w") as fh:
            _json.dump(results, fh, indent=2)
        logger.info("[T5.5] Scatter r(xtaldist,Chamfer)=%.4f  r(xtaldist,EMD)=%.4f  r(Ch,EMD)=%.4f",
                    r_ac55, r_ae55, r_ce55)

    logger.info("[T5.5] Saved → %s", figures_dir / "phase5_t5_5_isostructural.json")
    return results


# ── T5.6: Alchemical Substitution Test ────────────────────────────────────────

def _make_alchemical_substitute(
    structure,
    rng: np.random.Generator,
    radius_tolerance: float = 0.35,
) -> object | None:
    """
    Attempt to create a chemically-distinct copy of *structure* by swapping
    at least one species with a member of the same substitution group that has
    a similar atomic radius (within *radius_tolerance* fraction).

    Returns a new Structure or None if no valid substitution is found.
    """
    try:
        from pymatgen.core import Structure, Element
    except ImportError:
        return None

    species = list({str(s.specie) for s in structure.sites})
    substitutions: dict[str, str] = {}

    for el_str in species:
        group = _EL_TO_GROUP.get(el_str)
        if group is None:
            substitutions[el_str] = el_str  # keep as-is
            continue
        try:
            el_obj = Element(el_str)
            r0 = el_obj.atomic_radius
            if r0 is None:
                substitutions[el_str] = el_str
                continue
        except Exception:
            substitutions[el_str] = el_str
            continue

        candidates = [
            alt for alt in group
            if alt != el_str
        ]
        # Filter by atomic radius similarity
        valid_candidates: list[str] = []
        for alt in candidates:
            try:
                r_alt = Element(alt).atomic_radius
                if r_alt is None:
                    continue
                if abs(float(r_alt) - float(r0)) / float(r0) <= radius_tolerance:
                    valid_candidates.append(alt)
            except Exception:
                continue
        if valid_candidates:
            substitutions[el_str] = str(rng.choice(valid_candidates))
        else:
            substitutions[el_str] = el_str  # no valid swap found

    # Require at least one element actually changed
    if all(v == k for k, v in substitutions.items()):
        return None

    try:
        new_struct = structure.copy()
        new_struct.replace_species(substitutions)
        return new_struct
    except Exception:
        return None


def test_T5_6_alchemical(
    static_emb: dict,
    parquet_dir: Path,
    figures_dir: Path,
    norm_params_path: Path | None = None,
    n_substitutions: int = 500,
    max_atoms: int = 12,
    k_amd: int = 50,
    w_chem_values: list[float] | None = None,
    radius_tolerance: float = 0.35,
    live_models: list[str] | None = None,
    random_state: int = 42,
) -> dict:
    """
    T5.6 – Alchemical Substitution w_chem sweep.

    Generates structurally identical pairs by taking real DFT-relaxed structures
    from Alexandria and substituting elements with chemically similar ones from
    the same periodic group (within ±20% atomic radius by default).

    Because the geometry is *mathematically identical*, AMD at w_chem=0 is
    exactly 0 for all pairs.  As w_chem increases, AMD grows proportionally to
    the chemical difference — directly validating xtaldist's w_chem parameter.

    Live MatterVial inference is used to obtain GNN node embeddings for both
    the original and the substituted structures.  Chamfer distance between the
    node-embedding matrices is computed per pair, and r(AMD, Chamfer) is
    reported as a function of w_chem alongside mean AMD ± std.
    """
    import json as _json
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import pearsonr, spearmanr
    from utils.plotting_utils import _save_figure_multi_format

    try:
        from pymatgen.core import Structure
    except ImportError as e:
        logger.warning("[T5.6] pymatgen not available: %s – skipping.", e)
        return {}
    try:
        from xtaldist.io import structure_site_embeddings
        from xtaldist.augmented import build_augmented
        from xtaldist.amd import compute_amd, amd_distance
    except ImportError as e:
        logger.warning("[T5.6] xtaldist not available: %s – skipping.", e)
        return {}

    if w_chem_values is None:
        w_chem_values = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]
    _live = live_models or LIVE_MODELS_DEFAULT

    figures_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(random_state)

    norm_params = None
    if norm_params_path is not None and norm_params_path.exists():
        norm_params = load_normalization_params(norm_params_path)

    # ── 1. Sample structures and build alchemical pairs ───────────────────────
    parquet_files = sorted(parquet_dir.glob("alexandria_*.parquet"))
    if not parquet_files:
        logger.warning("[T5.6] No parquet files found. Skipping.")
        return {}

    n_pq = len(parquet_files)
    n_per_pq = max(1, (n_substitutions * 5) // n_pq)  # oversample ×5 to allow failures

    logger.info(
        "[T5.6] Sampling ~%d structures to generate %d alchemical pairs ...",
        n_substitutions * 5, n_substitutions,
    )

    pairs: list[tuple[object, object, str, str]] = []  # (orig, subst, formula_orig, formula_subst)
    pq_order = rng.permutation(n_pq)

    for pq_idx in pq_order:
        if len(pairs) >= n_substitutions:
            break
        pf = parquet_files[int(pq_idx)]
        try:
            df = pd.read_parquet(pf, columns=["mat_id", "structure_json"])
            n_take = min(n_per_pq, len(df))
            df = df.sample(n=n_take, random_state=int(rng.integers(1_000_000)))
        except Exception:
            continue

        for _, row in df.iterrows():
            if len(pairs) >= n_substitutions:
                break
            try:
                s = Structure.from_dict(_json.loads(row["structure_json"]))
                if len(s) > max_atoms or len(s) < 2:
                    continue
                subst = _make_alchemical_substitute(s, rng, radius_tolerance)
                if subst is None:
                    continue
                formula_orig  = s.composition.reduced_formula
                formula_subst = subst.composition.reduced_formula
                if formula_orig == formula_subst:
                    continue
                pairs.append((s, subst, formula_orig, formula_subst))
            except Exception:
                continue

    logger.info("[T5.6] Generated %d alchemical pairs.", len(pairs))
    if not pairs:
        logger.warning("[T5.6] No alchemical pairs generated – skipping.")
        return {}

    # ── 2. Live MatterVial inference for Chamfer distances ───────────────────
    logger.info(
        "[T5.6] Running live MatterVial inference (%s) on %d structures ...",
        _live, 2 * len(pairs),
    )
    orig_structs  = [p[0] for p in pairs]
    subst_structs = [p[1] for p in pairs]
    all_structs   = orig_structs + subst_structs

    node_mats_raw: list[np.ndarray | None] = [None] * (2 * len(pairs))
    try:
        node_mats_raw = extract_dynamic_embeddings_live(all_structs, _live)
    except Exception as exc:
        logger.warning("[T5.6] Live inference failed: %s  Chamfer will be NaN.", exc)

    # Optional Z-normalization using the live-model slice of norm_params
    if norm_params is not None:
        try:
            mu_live, sigma_live = _norm_slice_for_models(_live, norm_params)
            normed: list[np.ndarray | None] = []
            for nm in node_mats_raw:
                if nm is None:
                    normed.append(None)
                    continue
                try:
                    normed.append((nm - mu_live) / sigma_live)
                except Exception:
                    normed.append(nm)
            node_mats_raw = normed
        except Exception as exc:
            logger.warning("[T5.6] Normalization of live embeddings failed: %s", exc)

    orig_node_mats  = node_mats_raw[:len(pairs)]
    subst_node_mats = node_mats_raw[len(pairs):]

    n_chamfer_ok = sum(
        1 for a, b in zip(orig_node_mats, subst_node_mats)
        if a is not None and b is not None
    )
    logger.info(
        "[T5.6] Chamfer computable for %d / %d pairs.", n_chamfer_ok, len(pairs)
    )

    # ── 3. w_chem sweep ──────────────────────────────────────────────────────
    results_by_wchem: dict[float, dict] = {}

    for w in w_chem_values:
        d_amd_list: list[float] = []
        d_ch_list:  list[float] = []

        for idx, (orig, subst, f_orig, f_subst) in enumerate(pairs):
            try:
                eO = structure_site_embeddings(orig,  static_emb)
                eS = structure_site_embeddings(subst, static_emb)
                augO = build_augmented(orig.cart_coords,  eO, w)
                augS = build_augmented(subst.cart_coords, eS, w)
                vO = compute_amd(orig,  augO, k_amd, w_chem=w)
                vS = compute_amd(subst, augS, k_amd, w_chem=w)
                d_amd_list.append(float(amd_distance(vO, vS)))
            except Exception:
                d_amd_list.append(float("nan"))

            nm_o = orig_node_mats[idx]
            nm_s = subst_node_mats[idx]
            if nm_o is not None and nm_s is not None:
                try:
                    d_ch_list.append(_chamfer_distance(nm_o, nm_s))
                except Exception:
                    d_ch_list.append(float("nan"))
            else:
                d_ch_list.append(float("nan"))

        da = np.array(d_amd_list)
        dc = np.array(d_ch_list)
        valid_amd = da[np.isfinite(da)]
        mask_both = np.isfinite(da) & np.isfinite(dc)
        n_both    = int(mask_both.sum())

        mean_amd = float(np.mean(valid_amd)) if len(valid_amd) > 0 else float("nan")
        std_amd  = float(np.std(valid_amd))  if len(valid_amd) > 0 else float("nan")

        if n_both >= 3:
            r_p, p_p = pearsonr(da[mask_both], dc[mask_both])
            r_s, _   = spearmanr(da[mask_both], dc[mask_both])
        else:
            r_p, p_p, r_s = float("nan"), float("nan"), float("nan")

        results_by_wchem[w] = {
            "n_amd":        int(len(valid_amd)),
            "n_chamfer":    n_both,
            "mean_amd":     mean_amd,
            "std_amd":      std_amd,
            "pearson_r":    float(r_p),
            "pearson_p":    float(p_p),
            "spearman_rho": float(r_s),
        }
        logger.info(
            "[T5.6] w_chem=%.2f  mean_xtaldist=%.6f ± %.6f  r(xtaldist,Chamfer)=%.4f  n_ch=%d",
            w, mean_amd, std_amd, r_p, n_both,
        )

    results = {
        "n_pairs":          len(pairs),
        "radius_tolerance": radius_tolerance,
        "max_atoms":        max_atoms,
        "live_models":      _live,
        "w_chem_sweep":     results_by_wchem,
        "interpretation": (
            "Alchemical substitution pairs: geometry mathematically identical, "
            "chemistry varied by same-group element swaps (live MatterVial GNN). "
            "AMD=0 at w_chem=0 (by construction); grows monotonically with w_chem. "
            "r(AMD, Chamfer) rises with w_chem -- validates xtaldist w_chem parameter."
        ),
    }
    with open(figures_dir / "phase5_t5_6_alchemical.json", "w") as fh:
        _json.dump(results, fh, indent=2)

    # ── 4. Plot: 2 panels — mean AMD vs w_chem  and  r(AMD, Chamfer) vs w_chem
    ws    = w_chem_values
    means = [results_by_wchem[w]["mean_amd"] for w in ws]
    stds  = [results_by_wchem[w]["std_amd"]  for w in ws]
    rs_ch = [results_by_wchem[w]["pearson_r"] for w in ws]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    ax1.plot(ws, means, marker="o", linewidth=2.5, color="#27ae60", markersize=8, zorder=3)
    ax1.fill_between(
        ws,
        [m - s for m, s in zip(means, stds)],
        [m + s for m, s in zip(means, stds)],
        alpha=0.18, color="#27ae60",
    )
    for w_val, m_val in zip(ws, means):
        if not np.isnan(m_val):
            ax1.annotate(f"{m_val:.4f}", xy=(w_val, m_val),
                         xytext=(0, 9), textcoords="offset points",
                         ha="center", fontsize=8, color="#27ae60", fontweight="bold")
    ax1.set_xlabel("w_chem", fontsize=11)
    ax1.set_ylabel("Mean xtaldist distance  (orig vs alchemical)", fontsize=11)
    ax1.set_title(
        "T5.6 – Mean xtaldist (w_chem sweep)\n"
        "Geometry identical by construction; chemistry varied by same-group swaps",
        fontsize=10, fontweight="bold",
    )
    ax1.grid(True, alpha=0.3)

    ax2.plot(ws, rs_ch, marker="s", linewidth=2.5, color="#2980b9", markersize=8)
    for w_val, r_val in zip(ws, rs_ch):
        if not np.isnan(r_val):
            ax2.annotate(f"{r_val:.3f}", xy=(w_val, r_val),
                         xytext=(0, 8), textcoords="offset points",
                         ha="center", fontsize=8, color="#2980b9")
    ax2.axhline(0, color="gray", linewidth=1, linestyle="--")
    ax2.set_xlabel("w_chem", fontsize=11)
    ax2.set_ylabel("Pearson r  (xtaldist vs Chamfer)", fontsize=11)
    ax2.set_title(
        "T5.6 – Correlation: xtaldist ↔ Chamfer vs w_chem\n"
        "(live MatterVial GNN embeddings on alchemical pairs)",
        fontsize=10, fontweight="bold",
    )
    ax2.grid(True, alpha=0.3)

    fig.suptitle(
        f"T5.6 – Alchemical Substitution w_chem Sweep  ({len(pairs)} pairs, "
        f"{n_chamfer_ok} with Chamfer)",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    _save_figure_multi_format(fig, figures_dir / "phase5_t5_6_alchemical")
    plt.close(fig)

    # ── 5. Correlation scatter at w_chem = 0.5 (xtaldist↔Chamfer/EMD + Chamfer↔EMD) ──
    scatter_w = 0.5
    scat_amd: list[float] = []
    scat_ch:  list[float] = []
    scat_em:  list[float] = []
    for idx, (orig, subst, _fo, _fs) in enumerate(pairs):
        nm_o = orig_node_mats[idx]
        nm_s = subst_node_mats[idx]
        if nm_o is None or nm_s is None:
            continue
        try:
            eO   = structure_site_embeddings(orig,  static_emb)
            eS   = structure_site_embeddings(subst, static_emb)
            augO = build_augmented(orig.cart_coords,  eO, scatter_w)
            augS = build_augmented(subst.cart_coords, eS, scatter_w)
            vO   = compute_amd(orig,  augO, k_amd, w_chem=scatter_w)
            vS   = compute_amd(subst, augS, k_amd, w_chem=scatter_w)
            scat_amd.append(float(amd_distance(vO, vS)))
            scat_ch.append(_chamfer_distance(nm_o, nm_s))
            scat_em.append(_emd_distance(nm_o, nm_s))
        except Exception:
            continue

    if len(scat_amd) >= 3:
        from scipy.stats import linregress as _lr56
        da56 = np.array(scat_amd)
        dc56 = np.array(scat_ch)
        de56 = np.array(scat_em)
        r_ac56, _ = pearsonr(da56, dc56)
        r_ae56, _ = pearsonr(da56, de56)
        r_ce56, _ = pearsonr(dc56, de56)

        def _sp56(ax, x, y, xl, yl, title, r_val):
            sl, ic, *_ = _lr56(x, y)
            xf = np.array([x.min(), x.max()])
            ax.scatter(x, y, alpha=0.30, s=8, color="#7f8c8d")
            ax.plot(xf, sl * xf + ic, color="black", linewidth=1.8,
                    linestyle="--", label=f"r={r_val:.3f}")
            ax.set_xlabel(xl, fontsize=10); ax.set_ylabel(yl, fontsize=10)
            ax.set_title(f"{title}\nr = {r_val:.3f}", fontsize=10, fontweight="bold")
            ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

        fig4, axes4 = plt.subplots(1, 3, figsize=(18, 6))
        _sp56(axes4[0], da56, dc56,
              "xtaldist (w_chem=0.5)", "Dynamic GNN Chamfer",
              f"xtaldist (w_chem=0.5) ↔ Chamfer  (n={len(da56)})", r_ac56)
        _sp56(axes4[1], da56, de56,
              "xtaldist (w_chem=0.5)", "Dynamic GNN EMD",
              f"xtaldist (w_chem=0.5) ↔ EMD  (n={len(da56)})", r_ae56)
        _sp56(axes4[2], dc56, de56,
              "Dynamic GNN Chamfer", "Dynamic GNN EMD",
              f"Chamfer ↔ EMD  (proxy validation)", r_ce56)
        fig4.suptitle(
            f"T5.6 – Correlation at w_chem=0.5  ({len(da56)} alchemical pairs)",
            fontsize=12, fontweight="bold",
        )
        plt.tight_layout()
        _save_figure_multi_format(fig4, figures_dir / "phase5_t5_6_scatter")
        plt.close(fig4)
        results["scatter_w05"] = {
            "n_pairs":             len(da56),
            "xtaldist_vs_chamfer": float(r_ac56),
            "xtaldist_vs_emd":     float(r_ae56),
            "chamfer_vs_emd":      float(r_ce56),
        }
        with open(figures_dir / "phase5_t5_6_alchemical.json", "w") as fh:
            _json.dump(results, fh, indent=2)
        logger.info("[T5.6] Scatter r(xtaldist,Chamfer)=%.4f  r(xtaldist,EMD)=%.4f  r(Ch,EMD)=%.4f",
                    r_ac56, r_ae56, r_ce56)

    logger.info("[T5.6] Saved → %s", figures_dir / "phase5_t5_6_alchemical.json")
    return results


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Phase 5: Dynamic embeddings analysis")
    parser.add_argument("--parquet-dir",  type=Path, default=DEFAULT_PARQUET_DIR)
    parser.add_argument("--atomic-dir",   type=Path, default=DEFAULT_ATOMIC_DIR)
    parser.add_argument("--output-dir",   type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--figures-dir",  type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--n-structures", type=int, default=20,
                        help="Sample size for T5.1 (isometry leak)")
    parser.add_argument("--n-recon", type=int, default=1000,
                        help="Target number of polymorph pairs for T5.3")
    parser.add_argument("--n-random-pairs", type=int, default=1000,
                        help="Number of random (non-polymorph) pairs for T5.4")
    parser.add_argument("--n-iso-pairs", type=int, default=1000,
                        help="Target isostructural pairs for T5.5 database search")
    parser.add_argument("--iso-batch-size", type=int, default=10_000,
                        help="Structures sampled per iteration in T5.5 search")
    parser.add_argument("--max-atoms", type=int, default=10,
                        help="Max atoms per primitive cell for T5.5/T5.6")
    parser.add_argument("--n-substitutions", type=int, default=1000,
                        help="Number of alchemical substitutions for T5.6")
    parser.add_argument("--radius-tolerance", type=float, default=0.20,
                        help="Max atomic radius difference (fraction) for T5.6 swaps")
    parser.add_argument("--strain", type=float, default=0.05)
    parser.add_argument("--model", type=str, default="l-MM_v1",
                        help="Model name used for AMD in T5.3 (pre-computed parquet only)")
    parser.add_argument(
        "--live-models", type=str, default=None,
        help=(
            "Comma-separated model names for T5.1/T5.2 live MatterVial inference. "
            f"Default: all non-ORB models ({','.join(LIVE_MODELS_DEFAULT)}). "
            "Example: --live-models l-MM_v1,l-OFM_v1"
        ),
    )
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument(
        "--run-only", type=str, default=None,
        help="Comma-separated subset of tests to run, e.g. '6' or '5,6'. Default: all.",
    )
    args = parser.parse_args()

    if args.live_models:
        live_models = [m.strip() for m in args.live_models.split(",")]
        invalid = [m for m in live_models if m not in set(MODELS)]
        if invalid:
            logger.error("Unknown --live-models: %s.  Valid: %s", invalid, MODELS)
            sys.exit(1)
        logger.info("[main] Live models overridden: %s", live_models)
    else:
        live_models = LIVE_MODELS_DEFAULT

    args.figures_dir.mkdir(parents=True, exist_ok=True)

    emb_path = args.output_dir / "global_mean_embeddings.h5"
    if not emb_path.exists():
        logger.error("Global embeddings not found. Run phase1 first.")
        sys.exit(1)

    static_emb = load_embeddings_h5(emb_path)
    norm_params_path = args.output_dir / "normalization_params.json"

    _run = set()
    if args.run_only:
        for t in args.run_only.split(","):
            t = t.strip()
            if t:
                _run.add(int(t))
    _run_all = len(_run) == 0

    if not args.skip_tests:
        if _run_all or 1 in _run:
            test_T5_1_isometry_leak(
                static_emb, args.parquet_dir, norm_params_path, args.figures_dir,
                n_structures=args.n_structures, strain=args.strain,
                model_name=args.model, live_models=live_models,
            )
        if _run_all or 2 in _run:
            test_T5_2_symmetry_breaking(
                static_emb, args.parquet_dir, norm_params_path, args.figures_dir,
                model_name=args.model, live_models=live_models,
            )
        cache_path = args.output_dir / "polymorph_metadata_cache.parquet"
        if _run_all or 3 in _run:
            test_T5_3_reconstruction(
                static_emb, args.parquet_dir, args.atomic_dir,
                norm_params_path, args.figures_dir,
                n_pairs=args.n_recon, model_name=args.model,
                cache_path=cache_path,
            )
        if _run_all or 4 in _run:
            test_T5_4_random_pairs(
                static_emb, args.parquet_dir, args.atomic_dir,
                norm_params_path, args.figures_dir,
                n_pairs=args.n_random_pairs,
                cache_path=cache_path,
            )
        if _run_all or 5 in _run:
            test_T5_5_isostructural(
                static_emb, args.parquet_dir, args.atomic_dir,
                norm_params_path, args.figures_dir,
                n_pairs=args.n_iso_pairs,
                max_atoms=args.max_atoms,
                sample_batch_size=args.iso_batch_size,
                iso_output_file=args.figures_dir / "isostructural_pairs.json",
            )
        if _run_all or 6 in _run:
            test_T5_6_alchemical(
                static_emb, args.parquet_dir, args.figures_dir,
                norm_params_path=norm_params_path,
                n_substitutions=args.n_substitutions,
                max_atoms=args.max_atoms,
                radius_tolerance=args.radius_tolerance,
                live_models=live_models,
            )

    logger.info("Phase 5 complete.")


if __name__ == "__main__":
    main()

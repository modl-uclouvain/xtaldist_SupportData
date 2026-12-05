"""
Utility functions for generating and managing elemental embeddings from
Alexandria atomic feature parquets.

Embedding aggregation flow:
  1. Read atomic feature parquets (one at a time for memory efficiency).
  2. Group by element symbol; accumulate sum and count per model dimension.
  3. Compute mean = sum / count.
  4. Concatenate all models into one vector per element.
  5. Z-score normalize: subtract cross-element mean, divide by cross-element std.
  6. L2 normalize: project each element vector onto the unit hypersphere.
  7. Save to HDF5 (embeddings) + JSON (normalization params).
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Ordered list of all 11 model columns (feat_ prefix stripped in storage)
MODELS = [
    "MVL_Eform_MP_2019",
    "MVL_Efermi_MP_2019",
    "MVL_Bandgap_classifier_MP_2018",
    "MVL_Bandgap_MP_2018",
    "MVL_logK_MP_2019",
    "MVL_logG_MP_2019",
    "l-MM_v1",
    "l-OFM_v1",
    "ROOST_mpgap",
    "ROOST_oqmd_eform",
    "ORB_v3",
]

FEAT_COLS = [f"feat_{m}" for m in MODELS]

# ---------------------------------------------------------------------------
# Incremental aggregation
# ---------------------------------------------------------------------------

class ElementAggregator:
    """
    Online aggregator: accumulates sum and count of feature vectors per element
    across multiple parquet files without loading them all at once.
    """

    def __init__(self):
        self.sums: dict[str, dict[str, np.ndarray]] = {}   # element -> model -> sum
        self.counts: dict[str, dict[str, int]] = {}         # element -> model -> count
        self.sum_sq: dict[str, dict[str, np.ndarray]] = {}  # for variance computation

    def add_dataframe(self, df: pd.DataFrame, mat_id_filter: Optional[set] = None):
        """
        Process one atomic feature dataframe.

        Parameters
        ----------
        df : DataFrame with columns element + FEAT_COLS
        mat_id_filter : if provided, only include atoms whose mat_id is in this set
        """
        if mat_id_filter is not None:
            df = df[df["mat_id"].isin(mat_id_filter)]
            if df.empty:
                return

        for element, grp in df.groupby("element"):
            if element not in self.sums:
                self.sums[element] = {}
                self.counts[element] = {}
                self.sum_sq[element] = {}

            for col, model in zip(FEAT_COLS, MODELS):
                if col not in grp.columns:
                    continue
                # Drop rows where this model feature is None/NaN
                valid = grp[col].dropna()
                if valid.empty:
                    continue

                # Each cell is a list/array of floats
                arr = np.array(valid.tolist(), dtype=np.float32)  # (n_atoms, d)

                if model not in self.sums[element]:
                    self.sums[element][model] = np.zeros(arr.shape[1], dtype=np.float64)
                    self.counts[element][model] = 0
                    self.sum_sq[element][model] = np.zeros(arr.shape[1], dtype=np.float64)

                self.sums[element][model] += arr.sum(axis=0)
                self.sum_sq[element][model] += (arr ** 2).sum(axis=0)
                self.counts[element][model] += len(arr)

    def compute_means(self) -> dict[str, dict[str, np.ndarray]]:
        """Returns element -> model -> mean embedding array."""
        means = {}
        for element, model_sums in self.sums.items():
            means[element] = {}
            for model, s in model_sums.items():
                n = self.counts[element][model]
                means[element][model] = s / n if n > 0 else s
        return means

    def compute_stds(self) -> dict[str, dict[str, np.ndarray]]:
        """Returns element -> model -> std embedding array (per-dimension)."""
        stds = {}
        for element, model_sums in self.sums.items():
            stds[element] = {}
            for model, s in model_sums.items():
                n = self.counts[element][model]
                if n < 2:
                    dim = len(s)
                    stds[element][model] = np.zeros(dim, dtype=np.float64)
                    continue
                mean = s / n
                var = self.sum_sq[element][model] / n - mean ** 2
                stds[element][model] = np.sqrt(np.maximum(var, 0.0))
        return stds


def build_concatenated(
    per_model: dict[str, dict[str, np.ndarray]],
) -> dict[str, np.ndarray]:
    """
    Concatenate all model embeddings per element into a single vector.

    Only includes models present for that element. Elements missing all models
    are dropped with a warning.

    Returns dict[element_symbol, 1D np.ndarray].
    """
    result = {}
    for element, model_dict in per_model.items():
        parts = []
        for model in MODELS:
            if model in model_dict:
                parts.append(model_dict[model].astype(np.float64))
        if not parts:
            logger.warning("Element %s has no valid model embeddings, skipping.", element)
            continue
        result[element] = np.concatenate(parts)
    return result


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

def z_normalize(
    embeddings: dict[str, np.ndarray],
    params: Optional[dict] = None,
) -> tuple[dict[str, np.ndarray], dict]:
    """
    Z-score normalize embeddings across all elements per dimension.

    If `params` is provided, apply existing normalization (inference mode).
    Otherwise compute from the data.

    Returns (normalized_embeddings, params_dict).
    params_dict has keys "mean" and "std" (lists of floats, length = embedding dim).
    """
    symbols = sorted(embeddings.keys())
    mat = np.stack([embeddings[s] for s in symbols])  # (n_elements, d)

    if params is None:
        mu = mat.mean(axis=0)
        sigma = mat.std(axis=0)
        sigma = np.where(sigma < 1e-12, 1.0, sigma)  # avoid division by zero
        params = {"mean": mu.tolist(), "std": sigma.tolist()}
    else:
        mu = np.array(params["mean"])
        sigma = np.array(params["std"])

    normalized = {s: (embeddings[s] - mu) / sigma for s in symbols}
    return normalized, params


def l2_normalize(embeddings: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Project each element embedding onto the unit hypersphere."""
    result = {}
    for sym, vec in embeddings.items():
        norm = np.linalg.norm(vec)
        result[sym] = vec / norm if norm > 1e-12 else vec
    return result


# ---------------------------------------------------------------------------
# HDF5 I/O
# ---------------------------------------------------------------------------

def save_embeddings_h5(
    path: str | Path,
    concatenated: dict[str, np.ndarray],
    per_model: dict[str, dict[str, np.ndarray]],
):
    """
    Save embeddings to HDF5.

    Structure:
        /elements/<symbol>             (1D array, concatenated + normalized)
        /per_model/<symbol>/<model>    (1D array, raw per-model mean)
        /metadata/elements             (string dataset)
        /metadata/models               (string dataset)
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        # Concatenated embeddings
        grp_elem = f.create_group("elements")
        for sym, vec in sorted(concatenated.items()):
            grp_elem.create_dataset(sym, data=vec.astype(np.float64))

        # Per-model raw means
        grp_pm = f.create_group("per_model")
        for sym, model_dict in sorted(per_model.items()):
            grp_sym = grp_pm.create_group(sym)
            for model, vec in sorted(model_dict.items()):
                grp_sym.create_dataset(model, data=vec.astype(np.float64))

        # Metadata
        grp_meta = f.create_group("metadata")
        elements = sorted(concatenated.keys())
        grp_meta.create_dataset("elements", data=np.array(elements, dtype="S10"))
        grp_meta.create_dataset("models", data=np.array(MODELS, dtype="S50"))

    logger.info("Saved embeddings to %s (%d elements)", path, len(concatenated))


def load_embeddings_h5(path: str | Path) -> dict[str, np.ndarray]:
    """
    Load concatenated embeddings from HDF5 as dict[element_symbol, 1D array].
    This format is directly compatible with xtaldist's embedding API.
    """
    path = Path(path)
    result = {}
    with h5py.File(path, "r") as f:
        for sym in f["elements"].keys():
            result[sym] = f["elements"][sym][:]
    logger.info("Loaded embeddings from %s (%d elements)", path, len(result))
    return result


def load_per_model_h5(path: str | Path) -> dict[str, dict[str, np.ndarray]]:
    """Load per-model embeddings from HDF5."""
    path = Path(path)
    result = {}
    with h5py.File(path, "r") as f:
        for sym in f["per_model"].keys():
            result[sym] = {}
            for model in f["per_model"][sym].keys():
                result[sym][model] = f["per_model"][sym][model][:]
    return result


# ---------------------------------------------------------------------------
# Normalization params I/O
# ---------------------------------------------------------------------------

def save_normalization_params(path: str | Path, params: dict):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(params, f, indent=2)
    logger.info("Saved normalization params to %s", path)


def load_normalization_params(path: str | Path) -> dict:
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# xtaldist integration
# ---------------------------------------------------------------------------

def load_xtaldist_compatible(h5_path: str | Path) -> dict[str, np.ndarray]:
    """
    Load embeddings in the exact format expected by xtaldist's load_embeddings:
        dict[element_symbol -> 1D np.ndarray]

    The loaded file must be a concatenated+normalized embedding H5 file.
    """
    return load_embeddings_h5(h5_path)


def get_element_info() -> dict[str, dict]:
    """
    Returns a dict of element properties useful for plotting and Mantel tests.
    Includes electronegativity, atomic radius, period, group, IUPAC category.
    Uses pymatgen's Element for data.
    """
    from pymatgen.core.periodic_table import Element

    info = {}
    for z in range(1, 95):
        try:
            el = Element.from_Z(z)
            sym = el.symbol
            # Determine block (s/p/d/f) from orbital configuration
            block = "?"
            if z <= 2:
                block = "s"
            elif z <= 10:
                block = "p" if z <= 4 else ("d" if z > 4 else "p")
            elif z <= 18:
                block = "p" if z <= 12 else ("d" if z <= 12 else "p")
            elif z <= 36:
                block = "d"
            elif z <= 54:
                block = "p"
            elif z <= 86:
                block = "d" if z <= 80 else ("f" if z <= 86 else "d")
            else:
                block = "f"
            # Simpler heuristic: use period and group
            period = el.row
            group = el.group
            if group in [1, 2]:
                block = "s"
            elif group in [13, 14, 15, 16, 17, 18]:
                block = "p"
            elif 3 <= group <= 12:
                block = "d"
            elif z >= 57:
                block = "f"
            
            info[sym] = {
                "Z": z,
                "symbol": sym,
                "name": el.long_name,
                "period": el.row,
                "group": el.group,
                "block": block,
                "electronegativity": el.X if el.X is not None else float("nan"),
                "atomic_radius": float(el.atomic_radius) if el.atomic_radius is not None else float("nan"),
                "is_metal": el.is_metal,
                "is_transition_metal": el.is_transition_metal,
            }
        except Exception:
            pass
    return info

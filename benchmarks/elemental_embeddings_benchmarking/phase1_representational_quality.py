#!/usr/bin/env python3
"""
Phase 1 – Representational Quality Assessment
==============================================
Four tests to measure how much chemical information is encoded in the
Alexandria elemental embeddings vs. simpler baselines:

  RQ1 – Linear probing accuracy (logistic regression on embeddings)
  RQ2 – k-NN property retrieval (Jaccard overlap with chemical property neighbourhoods)
  RQ3 – UMAP trustworthiness & continuity (validates visual separation)
  RQ4 – Chemical analogy accuracy (embedding arithmetic, à la Word2Vec)

Each test compares four embedding types:
  - Alexandria (this work, 832-D)
  - Substitution (ICSD co-occurrence, 98-D)
  - Pettifor (modified Pettifor number, 1-D)
  - Random (Gaussian noise, 832-D, null baseline)

Usage:
    python phase1_representational_quality.py [--output-dir DIR] [--figures-dir DIR]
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

from utils.embedding_utils import load_embeddings_h5, get_element_info
from utils.plotting_utils import _save_figure_multi_format, FONT_SIZE_TITLE, FONT_SIZE_LABEL, FONT_SIZE_TICK, FONT_SIZE_LEGEND

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = _HERE / "elemental_embeddings"
DEFAULT_FIGURES_DIR = _HERE / "figures"

# ── Chemical analogy pairs ─────────────────────────────────────────────────────
# Format: (A, B, C, D) meaning "A is to B as C is to D"
# Vector query: B - A + C ≈ D
ANALOGY_PAIRS = [
    # Group 1 – period shifts
    ("Li", "Na", "K",  "Rb",  "Alkali metals period shift: Li:Na::K:Rb"),
    ("Li", "Na", "Rb", "Cs",  "Alkali metals: Li:Na::Rb:Cs"),
    ("Na", "K",  "Rb", "Cs",  "Alkali metals: Na:K::Rb:Cs"),
    # Group 2 – period shifts
    ("Be", "Mg", "Ca", "Sr",  "Alkaline earths: Be:Mg::Ca:Sr"),
    ("Mg", "Ca", "Sr", "Ba",  "Alkaline earths: Mg:Ca::Sr:Ba"),
    # Group 16 – chalcogens
    ("O",  "S",  "Se", "Te",  "Chalcogens: O:S::Se:Te"),
    ("S",  "Se", "Te", "Po",  "Chalcogens: S:Se::Te:Po"),
    # Group 17 – halogens
    ("F",  "Cl", "Br", "I",   "Halogens: F:Cl::Br:I"),
    ("Cl", "Br", "I",  "At",  "Halogens: Cl:Br::I:At"),
    # Transition metals – 3d vs 4d rows
    ("Ti", "V",  "Zr", "Nb",  "3d/4d: Ti:V::Zr:Nb"),
    ("V",  "Cr", "Nb", "Mo",  "3d/4d: V:Cr::Nb:Mo"),
    ("Cr", "Mn", "Mo", "Tc",  "3d/4d: Cr:Mn::Mo:Tc"),
    ("Fe", "Co", "Ru", "Rh",  "3d/4d: Fe:Co::Ru:Rh"),
    ("Co", "Ni", "Rh", "Pd",  "3d/4d: Co:Ni::Rh:Pd"),
    ("Ni", "Cu", "Pd", "Ag",  "3d/4d: Ni:Cu::Pd:Ag"),
    # 4d vs 5d rows
    ("Zr", "Nb", "Hf", "Ta",  "4d/5d: Zr:Nb::Hf:Ta"),
    ("Nb", "Mo", "Ta", "W",   "4d/5d: Nb:Mo::Ta:W"),
    ("Ru", "Rh", "Os", "Ir",  "4d/5d: Ru:Rh::Os:Ir"),
    ("Rh", "Pd", "Ir", "Pt",  "4d/5d: Rh:Pd::Ir:Pt"),
    ("Pd", "Ag", "Pt", "Au",  "4d/5d: Pd:Ag::Pt:Au"),
    # Period 2 – group shift
    ("Li", "Be", "Na", "Mg",  "Period shift: Li:Be::Na:Mg"),
    ("Be", "B",  "Mg", "Al",  "Period shift: Be:B::Mg:Al"),
    ("B",  "C",  "Al", "Si",  "Period shift: B:C::Al:Si"),
    ("C",  "N",  "Si", "P",   "Period shift: C:N::Si:P"),
    ("N",  "O",  "P",  "S",   "Period shift: N:O::P:S"),
]


# ── Helper: build aligned matrix ───────────────────────────────────────────────

def _align(emb: dict[str, np.ndarray], symbols: list[str]) -> np.ndarray:
    """Stack embeddings for a list of symbols; skip missing elements."""
    available = [s for s in symbols if s in emb]
    if len(available) < len(symbols):
        logger.debug("Missing %d/%d elements in embedding", len(symbols) - len(available), len(symbols))
    return np.stack([emb[s] for s in available]), available


def _load_baselines(common_symbols: list[str]) -> dict[str, dict[str, np.ndarray]]:
    """Load Pettifor, Substitution, and Random baselines for the common elements."""
    from xtaldist.embeddings import _pettifor, _substitution
    baselines = {}

    # Pettifor
    petti_raw = _pettifor()
    petti_common = {s: petti_raw[s] for s in common_symbols if s in petti_raw}
    baselines["Pettifor"] = petti_common

    # Substitution (ICSD)
    sub_raw = _substitution()
    sub_common = {s: sub_raw[s] for s in common_symbols if s in sub_raw}
    baselines["Substitution"] = sub_common

    # Random null baseline (same dim as Alexandria)
    rng = np.random.default_rng(42)
    rand_mat = rng.standard_normal((len(common_symbols), 832))
    rand_mat /= np.linalg.norm(rand_mat, axis=1, keepdims=True)
    baselines["Random"] = {s: rand_mat[i] for i, s in enumerate(common_symbols)}

    return baselines


# ── RQ1: Linear probing ────────────────────────────────────────────────────────

def rq1_linear_probing(
    embeddings_dict: dict[str, dict[str, np.ndarray]],
    element_info: dict,
    figures_dir: Path,
    prefix: str = "phase1_",
) -> dict:
    """
    Train a logistic regression classifier on each embedding type and evaluate
    accuracy on 4 chemical classification tasks via stratified k-fold CV.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import Pipeline
    import warnings

    logger.info("[RQ1] Linear probing accuracy ...")

    tasks = {
        "Metal/Non-metal":   lambda s: 1 if element_info.get(s, {}).get("is_metal", False) else 0,
        "Period":            lambda s: element_info.get(s, {}).get("period", -1),
        "Block (s/p/d/f)":   lambda s: element_info.get(s, {}).get("block", "?"),
        "Transition metal":  lambda s: 1 if element_info.get(s, {}).get("is_transition_metal", False) else 0,
    }

    results = {}  # {embedding_name: {task: accuracy}}

    for emb_name, emb in embeddings_dict.items():
        results[emb_name] = {}
        common_symbols = sorted(emb.keys())

        for task_name, label_fn in tasks.items():
            X, syms = _align(emb, common_symbols)
            y_raw = [label_fn(s) for s in syms]

            # Filter out unknown labels
            valid_mask = [str(lbl) not in ("-1", "?") for lbl in y_raw]
            X_v = X[valid_mask]
            y_v = [y_raw[i] for i in range(len(y_raw)) if valid_mask[i]]

            # Need at least 2 classes and 10 samples for CV
            unique_classes = list(set(y_v))
            if len(unique_classes) < 2 or len(y_v) < 10:
                results[emb_name][task_name] = float("nan")
                continue

            n_splits = min(5, min(np.bincount([unique_classes.index(c) for c in y_v])))
            n_splits = max(2, n_splits)

            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=42, C=1.0)),
            ])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
                scores = cross_val_score(pipe, X_v, y_v, cv=cv, scoring="accuracy")
            results[emb_name][task_name] = float(np.mean(scores))
            logger.info("  [RQ1] %s / %s: %.3f ± %.3f", emb_name, task_name, np.mean(scores), np.std(scores))

    # ── Plot ──────────────────────────────────────────────────────────────────
    task_names = list(tasks.keys())
    emb_names = list(results.keys())
    x = np.arange(len(task_names))
    width = 0.8 / len(emb_names)
    colors = plt.cm.tab10(np.linspace(0, 0.8, len(emb_names)))

    fig, ax = plt.subplots(figsize=(13, 7))
    for i, (emb_name, color) in enumerate(zip(emb_names, colors)):
        acc = [results[emb_name].get(t, float("nan")) for t in task_names]
        bars = ax.bar(x + i * width, acc, width * 0.9, label=emb_name, color=color, alpha=0.85)
        for bar, a in zip(bars, acc):
            if np.isfinite(a):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                        f"{a:.2f}", ha="center", va="bottom", fontsize=9)

    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.set_xticks(x + width * (len(emb_names) - 1) / 2)
    ax.set_xticklabels(task_names, fontsize=FONT_SIZE_LABEL)
    ax.set_ylabel("Cross-validated Accuracy", fontsize=FONT_SIZE_LABEL)
    ax.set_title("RQ1: Linear Probing Accuracy\n(how much chemical structure is linearly accessible?)",
                 fontsize=FONT_SIZE_TITLE, weight="bold")
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=FONT_SIZE_LEGEND, title="Embedding", title_fontsize=FONT_SIZE_LEGEND)
    ax.tick_params(labelsize=FONT_SIZE_TICK)
    plt.tight_layout()
    _save_figure_multi_format(fig, figures_dir / f"{prefix}rq1_linear_probing")
    plt.close(fig)

    return results


# ── RQ2: k-NN Property Retrieval ──────────────────────────────────────────────

def rq2_knn_jaccard(
    embeddings_dict: dict[str, dict[str, np.ndarray]],
    element_info: dict,
    figures_dir: Path,
    k: int = 5,
    prefix: str = "phase1_",
) -> dict:
    """
    For each element, find k nearest neighbours in embedding space and in
    each chemical property space. Compute mean Jaccard similarity.
    """
    from scipy.spatial.distance import pdist, squareform

    logger.info("[RQ2] k-NN Jaccard overlap (k=%d) ...", k)

    property_fns = {
        "Electronegativity": lambda s: element_info.get(s, {}).get("electronegativity", np.nan),
        "Atomic radius":     lambda s: element_info.get(s, {}).get("atomic_radius", np.nan),
        "Period":            lambda s: float(element_info.get(s, {}).get("period", np.nan)),
        "Group":             lambda s: float(element_info.get(s, {}).get("group", np.nan)),
    }

    results = {}

    for emb_name, emb in embeddings_dict.items():
        syms = sorted(emb.keys())
        X, syms = _align(emb, syms)
        D_emb = squareform(pdist(X, metric="euclidean"))
        n = len(syms)

        # k-NN in embedding space (exclude self)
        emb_neighbors = {}
        for i, s in enumerate(syms):
            row = D_emb[i].copy()
            row[i] = np.inf
            nn_idx = np.argsort(row)[:k]
            emb_neighbors[s] = set(syms[j] for j in nn_idx)

        prop_jaccards = {}
        for prop_name, prop_fn in property_fns.items():
            vals = np.array([prop_fn(s) for s in syms], dtype=float)
            valid = np.isfinite(vals)
            valid_syms = [s for s, v in zip(syms, valid) if v]
            valid_vals = vals[valid]

            if len(valid_syms) < k + 1:
                prop_jaccards[prop_name] = float("nan")
                continue

            D_prop = squareform(pdist(valid_vals.reshape(-1, 1), metric="euclidean"))
            jaccards = []
            for i, s in enumerate(valid_syms):
                if s not in emb_neighbors:
                    continue
                row = D_prop[i].copy()
                row[i] = np.inf
                prop_nn = set(valid_syms[j] for j in np.argsort(row)[:k])
                emb_nn = emb_neighbors[s]
                intersect = len(emb_nn & prop_nn)
                union = len(emb_nn | prop_nn)
                jaccards.append(intersect / union if union > 0 else 0.0)

            prop_jaccards[prop_name] = float(np.mean(jaccards))
            logger.info("  [RQ2] %s / %s: Jaccard = %.3f", emb_name, prop_name, prop_jaccards[prop_name])

        results[emb_name] = prop_jaccards

    # ── Plot ──────────────────────────────────────────────────────────────────
    prop_names = list(property_fns.keys())
    emb_names = list(results.keys())
    x = np.arange(len(prop_names))
    width = 0.8 / len(emb_names)
    colors = plt.cm.tab10(np.linspace(0, 0.8, len(emb_names)))

    fig, ax = plt.subplots(figsize=(13, 7))
    for i, (emb_name, color) in enumerate(zip(emb_names, colors)):
        vals = [results[emb_name].get(p, float("nan")) for p in prop_names]
        bars = ax.bar(x + i * width, vals, width * 0.9, label=emb_name, color=color, alpha=0.85)
        for bar, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                        f"{v:.3f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x + width * (len(emb_names) - 1) / 2)
    ax.set_xticklabels(prop_names, fontsize=FONT_SIZE_LABEL)
    ax.set_ylabel(f"Mean Jaccard Similarity (k={k} neighbours)", fontsize=FONT_SIZE_LABEL)
    ax.set_title(f"RQ2: k-NN Property Retrieval (k={k})\n(do embedding neighbours match chemical property neighbours?)",
                 fontsize=FONT_SIZE_TITLE, weight="bold")
    ax.set_ylim(0, max(0.5, ax.get_ylim()[1]))
    ax.legend(fontsize=FONT_SIZE_LEGEND, title="Embedding", title_fontsize=FONT_SIZE_LEGEND)
    ax.tick_params(labelsize=FONT_SIZE_TICK)
    plt.tight_layout()
    _save_figure_multi_format(fig, figures_dir / f"{prefix}rq2_knn_jaccard")
    plt.close(fig)

    return results


# ── RQ3: UMAP Trustworthiness & Continuity ─────────────────────────────────────

def rq3_trustworthiness(
    embeddings_dict: dict[str, dict[str, np.ndarray]],
    figures_dir: Path,
    k_values: list[int] = None,
    prefix: str = "phase1_",
) -> dict:
    """
    Compute trustworthiness and continuity for UMAP projections of each embedding.
    Trustworthiness ≈ 1 means UMAP neighbours are true high-D neighbours.
    """
    from sklearn.manifold import trustworthiness as sklearn_trust

    if k_values is None:
        k_values = [5, 10, 20]

    logger.info("[RQ3] Computing UMAP trustworthiness & continuity ...")

    # Also try PCA for speed comparison
    def _project(X: np.ndarray, method: str = "umap") -> np.ndarray:
        if method == "umap":
            try:
                import umap
                reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
                return reducer.fit_transform(X)
            except Exception as e:
                logger.warning("UMAP failed (%s), falling back to PCA", e)
                method = "pca"
        if method == "pca":
            from sklearn.decomposition import PCA
            return PCA(n_components=2, random_state=42).fit_transform(X)

    results = {}

    for emb_name, emb in embeddings_dict.items():
        syms = sorted(emb.keys())
        X, syms = _align(emb, syms)

        if len(syms) < 10:
            logger.warning("[RQ3] Skipping %s: too few elements", emb_name)
            continue

        X_2d = _project(X, "umap")
        emb_results = {"k_values": k_values, "trustworthiness": [], "continuity": []}

        for k in k_values:
            if k >= len(syms):
                continue
            t = float(sklearn_trust(X, X_2d, n_neighbors=k))
            emb_results["trustworthiness"].append(t)
            logger.info("  [RQ3] %s k=%d: T=%.3f", emb_name, k, t)

        results[emb_name] = emb_results

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.tab10(np.linspace(0, 0.8, len(results)))

    for (emb_name, res), color in zip(results.items(), colors):
        k_vals = res["k_values"][:len(res["trustworthiness"])]
        ax.plot(k_vals, res["trustworthiness"], "o-", label=emb_name, color=color,
                linewidth=2, markersize=8)

    ax.set_xlabel("k (number of neighbours)", fontsize=FONT_SIZE_LABEL)
    ax.set_ylabel("Trustworthiness", fontsize=FONT_SIZE_LABEL)
    ax.set_title("RQ3: UMAP Trustworthiness\n(are 2D neighbours true high-D neighbours?)",
                 fontsize=FONT_SIZE_TITLE, weight="bold")
    ax.set_ylim(0, 1.05)
    ax.axhline(y=1.0, color="gray", linewidth=0.5, linestyle="--")
    ax.legend(fontsize=FONT_SIZE_LEGEND, title="Embedding", title_fontsize=FONT_SIZE_LEGEND)
    ax.tick_params(labelsize=FONT_SIZE_TICK)
    plt.tight_layout()
    _save_figure_multi_format(fig, figures_dir / f"{prefix}rq3_trustworthiness")
    plt.close(fig)

    return results


# ── RQ4: Chemical Analogy ──────────────────────────────────────────────────────

def rq4_analogy(
    embeddings_dict: dict[str, dict[str, np.ndarray]],
    figures_dir: Path,
    prefix: str = "phase1_",
) -> dict:
    """
    Chemical analogy test: "A is to B as C is to D"
    Query = B - A + C, answer = nearest neighbour to query (excluding A, B, C).
    Accuracy = fraction of analogies where D is the top-1 nearest neighbour.
    """
    logger.info("[RQ4] Chemical analogy test (%d pairs) ...", len(ANALOGY_PAIRS))

    results = {}

    for emb_name, emb in embeddings_dict.items():
        correct = 0
        top3_correct = 0
        answered = 0
        failures = []

        for A, B, C, D, desc in ANALOGY_PAIRS:
            if not all(s in emb for s in [A, B, C, D]):
                continue
            answered += 1

            # Query: B - A + C should ≈ D
            query = emb[B] - emb[A] + emb[C]

            # Find nearest neighbour (exclude A, B, C from candidates)
            exclude = {A, B, C}
            candidates = [(s, emb[s]) for s in emb if s not in exclude]
            dists = [(s, float(np.linalg.norm(query - v))) for s, v in candidates]
            dists.sort(key=lambda x: x[1])

            top1 = dists[0][0]
            top3 = [d[0] for d in dists[:3]]

            if top1 == D:
                correct += 1
            elif D in top3:
                top3_correct += 1
            else:
                failures.append((desc, f"got {top1}"))

        top1_acc = correct / answered if answered > 0 else 0.0
        top3_acc = (correct + top3_correct) / answered if answered > 0 else 0.0
        results[emb_name] = {
            "top1_accuracy": top1_acc,
            "top3_accuracy": top3_acc,
            "answered": answered,
            "correct_top1": correct,
        }
        logger.info("  [RQ4] %s: Top-1=%.3f  Top-3=%.3f  (%d/%d analogies answered)",
                    emb_name, top1_acc, top3_acc, answered, len(ANALOGY_PAIRS))
        for f in failures[:5]:
            logger.debug("    FAIL: %s → %s", f[0], f[1])

    # ── Plot ──────────────────────────────────────────────────────────────────
    emb_names = list(results.keys())
    top1 = [results[n]["top1_accuracy"] for n in emb_names]
    top3 = [results[n]["top3_accuracy"] for n in emb_names]
    x = np.arange(len(emb_names))
    width = 0.35
    colors = plt.cm.tab10(np.linspace(0, 0.8, len(emb_names)))

    fig, ax = plt.subplots(figsize=(11, 7))
    bars1 = ax.bar(x - width / 2, top1, width, label="Top-1 accuracy",
                   color=[c for c in colors], alpha=0.85)
    bars2 = ax.bar(x + width / 2, top3, width, label="Top-3 accuracy",
                   color=[c for c in colors], alpha=0.45, edgecolor=[c for c in colors], linewidth=1.5)

    for bar, v in list(zip(bars1, top1)) + list(zip(bars2, top3)):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{v:.2f}", ha="center", va="bottom", fontsize=FONT_SIZE_TICK)

    ax.set_xticks(x)
    ax.set_xticklabels(emb_names, fontsize=FONT_SIZE_LABEL)
    ax.set_ylabel("Analogy Accuracy", fontsize=FONT_SIZE_LABEL)
    ax.set_title(f"RQ4: Chemical Analogy Accuracy ({len(ANALOGY_PAIRS)} pairs)\n"
                 "\"A is to B as C is to D\" — fraction of correct nearest-neighbour answers",
                 fontsize=FONT_SIZE_TITLE, weight="bold")
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=FONT_SIZE_LEGEND)
    ax.tick_params(labelsize=FONT_SIZE_TICK)

    # Add annotation for the total pairs
    ax.text(0.97, 0.97, f"n={results[emb_names[0]]['answered']} analogy pairs",
            transform=ax.transAxes, ha="right", va="top", fontsize=FONT_SIZE_TICK,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))
    plt.tight_layout()
    _save_figure_multi_format(fig, figures_dir / f"{prefix}rq4_analogy")
    plt.close(fig)

    return results


# ── Summary table ──────────────────────────────────────────────────────────────

def plot_summary_radar(all_results: dict, figures_dir: Path, prefix: str = "phase1_"):
    """
    Spider/radar plot summarising all 4 metrics for each embedding type.
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        logger.warning("Plotly not available, skipping summary radar")
        return

    rq1, rq2, rq3, rq4 = all_results["rq1"], all_results["rq2"], all_results["rq3"], all_results["rq4"]
    emb_names = list(rq4.keys())

    categories = [
        "Linear probing\n(metal/non-metal)",
        "Linear probing\n(period)",
        "Linear probing\n(transition metal)",
        "k-NN Jaccard\n(electronegativity)",
        "k-NN Jaccard\n(group)",
        "Analogy accuracy\n(Top-1)",
    ]

    fig = go.Figure()
    colors_plotly = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    for emb_name, color in zip(emb_names, colors_plotly):
        vals = [
            rq1.get(emb_name, {}).get("Metal/Non-metal", 0.0) or 0.0,
            rq1.get(emb_name, {}).get("Period", 0.0) or 0.0,
            rq1.get(emb_name, {}).get("Transition metal", 0.0) or 0.0,
            rq2.get(emb_name, {}).get("Electronegativity", 0.0) or 0.0,
            rq2.get(emb_name, {}).get("Group", 0.0) or 0.0,
            rq4.get(emb_name, {}).get("top1_accuracy", 0.0) or 0.0,
        ]
        vals_plot = [float(v) if v is not None and np.isfinite(float(v)) else 0.0 for v in vals]
        vals_plot_closed = vals_plot + [vals_plot[0]]
        cats_closed = categories + [categories[0]]

        fig.add_trace(go.Scatterpolar(
            r=vals_plot_closed,
            theta=cats_closed,
            fill="toself",
            name=emb_name,
            line=dict(color=color, width=2),
            fillcolor=color,
            opacity=0.3,
        ))

    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        showlegend=True,
        title="Representational Quality Summary",
        font=dict(size=14),
        width=700,
        height=600,
    )

    html_path = figures_dir / f"{prefix}rq_summary_radar.html"
    fig.write_html(str(html_path))
    logger.info("Saved %s", html_path)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Phase 1 – Representational quality assessment")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--figures-dir", type=Path, default=DEFAULT_FIGURES_DIR)
    parser.add_argument("--skip-rq3", action="store_true", help="Skip UMAP trustworthiness (slow)")
    args = parser.parse_args()

    args.figures_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Load Alexandria embeddings
    h5_path = args.output_dir / "global_mean_embeddings.h5"
    if not h5_path.exists():
        logger.error("Embeddings not found at %s. Run phase1_global_embeddings.py first.", h5_path)
        sys.exit(1)

    logger.info("Loading Alexandria embeddings from %s", h5_path)
    alexandria_emb = load_embeddings_h5(h5_path)
    element_info = get_element_info()

    common_symbols = sorted(alexandria_emb.keys())
    logger.info("Alexandria: %d elements, dim=%d", len(common_symbols),
                next(iter(alexandria_emb.values())).shape[0])

    # Load baselines
    logger.info("Loading baseline embeddings ...")
    baselines = _load_baselines(common_symbols)

    embeddings_dict = {"MatterVial Atomic-level Static (832D)": alexandria_emb, **baselines}

    all_results = {}

    # RQ1: Linear probing
    logger.info("=" * 60)
    all_results["rq1"] = rq1_linear_probing(embeddings_dict, element_info, args.figures_dir)

    # RQ2: k-NN Jaccard
    logger.info("=" * 60)
    all_results["rq2"] = rq2_knn_jaccard(embeddings_dict, element_info, args.figures_dir)

    # RQ3: Trustworthiness (can be slow)
    logger.info("=" * 60)
    if not args.skip_rq3:
        all_results["rq3"] = rq3_trustworthiness(embeddings_dict, args.figures_dir)
    else:
        logger.info("[RQ3] Skipped (--skip-rq3)")
        all_results["rq3"] = {}

    # RQ4: Analogy
    logger.info("=" * 60)
    all_results["rq4"] = rq4_analogy(embeddings_dict, args.figures_dir)

    # Summary radar
    plot_summary_radar(all_results, args.figures_dir)  # prefix defaults to "phase1_"

    # Save all results as JSON
    def _json_safe(obj):
        if isinstance(obj, (np.floating, np.integer)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: _json_safe(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_json_safe(v) for v in obj]
        return obj

    out_json = args.figures_dir / "phase1_representational_quality.json"
    with open(out_json, "w") as f:
        json.dump(_json_safe(all_results), f, indent=2)
    logger.info("All results saved to %s", out_json)

    # Print compact summary
    logger.info("=" * 60)
    logger.info("SUMMARY")
    logger.info("=" * 60)
    for emb_name in embeddings_dict:
        lp_metal = all_results["rq1"].get(emb_name, {}).get("Metal/Non-metal", float("nan"))
        lp_period = all_results["rq1"].get(emb_name, {}).get("Period", float("nan"))
        lp_trans = all_results["rq1"].get(emb_name, {}).get("Transition metal", float("nan"))
        jaccard_eneg = all_results["rq2"].get(emb_name, {}).get("Electronegativity", float("nan"))
        analogy_top1 = all_results["rq4"].get(emb_name, {}).get("top1_accuracy", float("nan"))
        logger.info(
            "  %-30s  LP(metal)=%.2f  LP(period)=%.2f  LP(trans)=%.2f  Jaccard(eneg)=%.3f  Analogy@1=%.2f",
            emb_name, lp_metal, lp_period, lp_trans, jaccard_eneg, analogy_top1,
        )


if __name__ == "__main__":
    main()

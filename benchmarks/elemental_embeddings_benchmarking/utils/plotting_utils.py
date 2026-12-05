"""
Visualization utilities for the Alexandria elemental embedding pipeline.
Supports multiple output formats: PNG, JPG (300 dpi), SVG, and interactive Plotly HTML.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

logger = logging.getLogger(__name__)

# Default font sizes for all plots
FONT_SIZE_TITLE = 16
FONT_SIZE_LABEL = 14
FONT_SIZE_TICK = 12
FONT_SIZE_LEGEND = 12


def _save_figure_multi_format(fig, base_path: Path, dpi_jpg: int = 300):
    """Save figure in PNG, JPG (300 dpi), and SVG formats."""
    base_path = Path(base_path)
    base_stem = base_path.stem
    base_dir = base_path.parent
    
    # PNG (default)
    png_path = base_dir / f"{base_stem}.png"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    logger.info("Saved %s", png_path)
    
    # JPG (300 dpi)
    jpg_path = base_dir / f"{base_stem}.jpg"
    fig.savefig(jpg_path, dpi=dpi_jpg, bbox_inches="tight", format="jpg")
    logger.info("Saved %s", jpg_path)
    
    # SVG (vector)
    svg_path = base_dir / f"{base_stem}.svg"
    fig.savefig(svg_path, bbox_inches="tight", format="svg")
    logger.info("Saved %s", svg_path)

# Periodic table layout: (group, period) for standard elements
_PERIOD_GROUP = {
    "H": (1, 1), "He": (18, 1),
    "Li": (1, 2), "Be": (2, 2), "B": (13, 2), "C": (14, 2), "N": (15, 2), "O": (16, 2), "F": (17, 2), "Ne": (18, 2),
    "Na": (1, 3), "Mg": (2, 3), "Al": (13, 3), "Si": (14, 3), "P": (15, 3), "S": (16, 3), "Cl": (17, 3), "Ar": (18, 3),
    "K": (1, 4), "Ca": (2, 4), "Sc": (3, 4), "Ti": (4, 4), "V": (5, 4), "Cr": (6, 4), "Mn": (7, 4), "Fe": (8, 4), "Co": (9, 4),
    "Ni": (10, 4), "Cu": (11, 4), "Zn": (12, 4), "Ga": (13, 4), "Ge": (14, 4), "As": (15, 4), "Se": (16, 4), "Br": (17, 4), "Kr": (18, 4),
    "Rb": (1, 5), "Sr": (2, 5), "Y": (3, 5), "Zr": (4, 5), "Nb": (5, 5), "Mo": (6, 5), "Tc": (7, 5), "Ru": (8, 5), "Rh": (9, 5),
    "Pd": (10, 5), "Ag": (11, 5), "Cd": (12, 5), "In": (13, 5), "Sn": (14, 5), "Sb": (15, 5), "Te": (16, 5), "I": (17, 5), "Xe": (18, 5),
    "Cs": (1, 6), "Ba": (2, 6), "La": (3, 6), "Ce": (4, 6), "Pr": (5, 6), "Nd": (6, 6), "Pm": (7, 6), "Sm": (8, 6), "Eu": (9, 6),
    "Gd": (10, 6), "Tb": (11, 6), "Dy": (12, 6), "Ho": (13, 6), "Er": (14, 6), "Tm": (15, 6), "Yb": (16, 6), "Lu": (17, 6),
    "Hf": (4, 6), "Ta": (5, 6), "W": (6, 6), "Re": (7, 6), "Os": (8, 6), "Ir": (9, 6), "Pt": (10, 6), "Au": (11, 6),
    "Hg": (12, 6), "Tl": (13, 6), "Pb": (14, 6), "Bi": (15, 6), "Po": (16, 6), "At": (17, 6), "Rn": (18, 6),
    "Fr": (1, 7), "Ra": (2, 7), "Ac": (3, 7), "Th": (4, 7), "Pa": (5, 7), "U": (6, 7), "Np": (7, 7), "Pu": (8, 7),
}


def plot_elemental_projection(
    coords_2d: np.ndarray,
    symbols: list[str],
    element_info: dict,
    method: str,
    save_path: str | Path,
    title: str = "",
    color_by: str = "group",
    figsize: tuple = (14, 10),
):
    """
    2D projection of elemental embeddings with element labels.
    Saves in PNG, JPG (300 dpi), SVG, and interactive Plotly HTML formats.

    Parameters
    ----------
    coords_2d : (n_elements, 2) projected coordinates
    symbols   : list of element symbols, aligned with coords_2d rows
    element_info : dict from embedding_utils.get_element_info()
    method    : label for the projection method (e.g. 'UMAP', 'PCA')
    color_by  : 'group', 'period', 'is_metal', or 'electronegativity'
    save_path : output file path (without extension)
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Matplotlib version
    fig, ax = plt.subplots(figsize=figsize)

    # Build color array
    cmap_discrete = plt.cm.tab20
    if color_by == "is_metal":
        colors = ["#e6194b" if element_info.get(s, {}).get("is_metal", False) else "#3cb44b" for s in symbols]
        legend_handles = [
            mpatches.Patch(color="#e6194b", label="Metal"),
            mpatches.Patch(color="#3cb44b", label="Non-metal"),
        ]
        ax.scatter(coords_2d[:, 0], coords_2d[:, 1], c=colors, s=100, alpha=0.8)
        ax.legend(handles=legend_handles, loc="upper right", fontsize=FONT_SIZE_LEGEND)
    elif color_by == "period":
        periods = np.array([element_info.get(s, {}).get("period", 0) for s in symbols])
        sc = ax.scatter(coords_2d[:, 0], coords_2d[:, 1], c=periods, cmap="viridis", s=100, alpha=0.8)
        cbar = plt.colorbar(sc, ax=ax, label="Period")
        cbar.ax.tick_params(labelsize=FONT_SIZE_TICK)
    elif color_by == "electronegativity":
        eneg = np.array([element_info.get(s, {}).get("electronegativity", np.nan) for s in symbols])
        sc = ax.scatter(coords_2d[:, 0], coords_2d[:, 1], c=eneg, cmap="plasma", s=100, alpha=0.8)
        cbar = plt.colorbar(sc, ax=ax, label="Electronegativity")
        cbar.ax.tick_params(labelsize=FONT_SIZE_TICK)
    else:  # group
        groups = np.array([element_info.get(s, {}).get("group", 0) for s in symbols])
        sc = ax.scatter(coords_2d[:, 0], coords_2d[:, 1], c=groups, cmap=cmap_discrete, s=100, alpha=0.8)
        cbar = plt.colorbar(sc, ax=ax, label="Group")
        cbar.ax.tick_params(labelsize=FONT_SIZE_TICK)

    # Annotate each element with larger font
    for i, sym in enumerate(symbols):
        ax.annotate(sym, (coords_2d[i, 0], coords_2d[i, 1]),
                    fontsize=10, ha="center", va="bottom", alpha=0.9, weight="bold")

    ax.set_title(f"{title}\n{method} projection of elemental embeddings (colored by {color_by})", 
                 fontsize=FONT_SIZE_TITLE, weight="bold")
    ax.set_xlabel(f"{method} dim 1", fontsize=FONT_SIZE_LABEL)
    ax.set_ylabel(f"{method} dim 2", fontsize=FONT_SIZE_LABEL)
    ax.tick_params(labelsize=FONT_SIZE_TICK)

    plt.tight_layout()
    _save_figure_multi_format(fig, save_path.with_suffix(""))
    plt.close(fig)

    # Plotly interactive HTML version
    try:
        import plotly.graph_objects as go
        
        # Determine colors for Plotly
        if color_by == "is_metal":
            color_vals = [1 if element_info.get(s, {}).get("is_metal", False) else 0 for s in symbols]
            colorscale = [[0, "#3cb44b"], [1, "#e6194b"]]
            colorbar_title = "Metal"
        elif color_by == "period":
            color_vals = [element_info.get(s, {}).get("period", 0) for s in symbols]
            colorscale = "viridis"
            colorbar_title = "Period"
        elif color_by == "electronegativity":
            color_vals = [element_info.get(s, {}).get("electronegativity", np.nan) for s in symbols]
            colorscale = "plasma"
            colorbar_title = "Electronegativity"
        else:  # group
            color_vals = [element_info.get(s, {}).get("group", 0) for s in symbols]
            # Create custom colorscale for groups (1-18)
            colorscale = [
                [0.00, "#1f77b4"], [0.06, "#ff7f0e"], [0.11, "#2ca02c"], [0.17, "#d62728"],
                [0.22, "#9467bd"], [0.28, "#8c564b"], [0.33, "#e377c2"], [0.39, "#7f7f7f"],
                [0.44, "#bcbd22"], [0.50, "#17becf"], [0.56, "#aec7e8"], [0.61, "#ffbb78"],
                [0.67, "#98df8a"], [0.72, "#ff9896"], [0.78, "#c5b0d5"], [0.83, "#c49c94"],
                [0.89, "#f7b6d2"], [1.00, "#c7c7c7"],
            ]
            colorbar_title = "Group"

        fig_plotly = go.Figure(data=go.Scatter(
            x=coords_2d[:, 0],
            y=coords_2d[:, 1],
            mode="markers+text",
            text=symbols,
            textposition="top center",
            textfont=dict(size=12, color="black"),
            marker=dict(
                size=12,
                color=color_vals,
                colorscale=colorscale,
                showscale=True,
                colorbar=dict(title=colorbar_title, thickness=15, len=0.7),
                line=dict(width=1, color="white"),
            ),
            hovertemplate="<b>%{text}</b><br>%{x:.3f}, %{y:.3f}<extra></extra>",
        ))

        fig_plotly.update_layout(
            title=f"{title}<br>{method} projection of elemental embeddings (colored by {color_by})",
            xaxis_title=f"{method} dim 1",
            yaxis_title=f"{method} dim 2",
            hovermode="closest",
            font=dict(size=14),
            width=1000,
            height=800,
            template="plotly_white",
        )

        html_path = save_path.parent / f"{save_path.stem}_interactive.html"
        fig_plotly.write_html(str(html_path))
        logger.info("Saved %s", html_path)
    except ImportError:
        logger.warning("Plotly not available, skipping interactive HTML")


def plot_distance_heatmap(
    distance_matrix: np.ndarray,
    symbols: list[str],
    save_path: str | Path,
    title: str = "Elemental Distance Matrix",
    figsize: tuple = (14, 12),
):
    """Heatmap of the pairwise elemental distance matrix."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(distance_matrix, cmap="viridis_r", aspect="auto")
    cbar = plt.colorbar(im, ax=ax, label="Distance")
    cbar.ax.tick_params(labelsize=FONT_SIZE_TICK)
    ax.set_xticks(range(len(symbols)))
    ax.set_yticks(range(len(symbols)))
    ax.set_xticklabels(symbols, rotation=90, fontsize=FONT_SIZE_TICK)
    ax.set_yticklabels(symbols, fontsize=FONT_SIZE_TICK)
    ax.set_title(title, fontsize=FONT_SIZE_TITLE, weight="bold")
    plt.tight_layout()
    _save_figure_multi_format(fig, save_path.with_suffix(""))
    plt.close(fig)
    return fig


def plot_property_projection(
    coords_2d: np.ndarray,
    labels: list[str],
    property_values: np.ndarray,
    property_name: str,
    save_path: str | Path,
    title: str = "",
    cmap: str = "plasma",
    figsize: tuple = (12, 9),
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    annotate: bool = False,
):
    """
    Scatter plot of 2D projection colored by a scalar property.

    Parameters
    ----------
    coords_2d        : (n, 2) projected coordinates
    labels           : list of n labels (e.g. mat_ids)
    property_values  : (n,) scalar values for coloring
    property_name    : human-readable property name for colorbar
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=figsize)
    sc = ax.scatter(coords_2d[:, 0], coords_2d[:, 1],
                    c=property_values, cmap=cmap, s=30, alpha=0.7,
                    vmin=vmin, vmax=vmax)
    cbar = plt.colorbar(sc, ax=ax, label=property_name)
    cbar.ax.tick_params(labelsize=FONT_SIZE_TICK)
    if annotate:
        for i, lbl in enumerate(labels):
            ax.annotate(lbl, (coords_2d[i, 0], coords_2d[i, 1]), fontsize=6, alpha=0.6)
    ax.set_title(f"{title}\nProjection colored by {property_name}", fontsize=FONT_SIZE_TITLE, weight="bold")
    ax.set_xlabel("Component 1", fontsize=FONT_SIZE_LABEL)
    ax.set_ylabel("Component 2", fontsize=FONT_SIZE_LABEL)
    ax.tick_params(labelsize=FONT_SIZE_TICK)
    plt.tight_layout()
    _save_figure_multi_format(fig, save_path.with_suffix(""))
    plt.close(fig)
    return fig


def plot_metal_insulator_boundary(
    coords_2d: np.ndarray,
    is_metal: np.ndarray,
    save_path: str | Path,
    title: str = "Metal vs Non-metal",
    figsize: tuple = (11, 8),
):
    """Scatter plot with metals/non-metals highlighted."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=figsize)
    colors = np.where(is_metal, "#d62728", "#1f77b4")
    ax.scatter(coords_2d[:, 0], coords_2d[:, 1], c=colors, s=30, alpha=0.6)
    handles = [
        mpatches.Patch(color="#d62728", label="Metal (band gap = 0)"),
        mpatches.Patch(color="#1f77b4", label="Non-metal (band gap > 0)"),
    ]
    ax.legend(handles=handles, loc="upper right", fontsize=FONT_SIZE_LEGEND)
    ax.set_title(f"{title}", fontsize=FONT_SIZE_TITLE, weight="bold")
    ax.set_xlabel("Component 1", fontsize=FONT_SIZE_LABEL)
    ax.set_ylabel("Component 2", fontsize=FONT_SIZE_LABEL)
    ax.tick_params(labelsize=FONT_SIZE_TICK)
    plt.tight_layout()
    _save_figure_multi_format(fig, save_path.with_suffix(""))
    plt.close(fig)
    return fig


def plot_correlation_analysis(
    x: np.ndarray,
    y: np.ndarray,
    xlabel: str,
    ylabel: str,
    save_path: str | Path,
    title: str = "Correlation Analysis",
    figsize: tuple = (10, 7),
):
    """Simple scatter with Pearson r annotation."""
    from scipy import stats as sp_stats
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    mask = np.isfinite(x) & np.isfinite(y)
    r, pval = sp_stats.pearsonr(x[mask], y[mask])
    fig, ax = plt.subplots(figsize=figsize)
    ax.scatter(x[mask], y[mask], s=30, alpha=0.5)
    ax.set_xlabel(xlabel, fontsize=FONT_SIZE_LABEL)
    ax.set_ylabel(ylabel, fontsize=FONT_SIZE_LABEL)
    ax.set_title(f"{title}\nPearson r = {r:.3f}, p = {pval:.2e}", fontsize=FONT_SIZE_TITLE, weight="bold")
    ax.tick_params(labelsize=FONT_SIZE_TICK)
    plt.tight_layout()
    _save_figure_multi_format(fig, save_path.with_suffix(""))
    plt.close(fig)
    return fig, r, pval


def plot_knn_comparison(
    results: list[dict],
    save_path: str | Path,
    title: str = "k-NN Classification: Global vs Hull Embeddings",
    figsize: tuple = (10, 7),
):
    """
    Bar chart comparing k-NN accuracy across embedding types.

    Parameters
    ----------
    results : list of dicts with keys 'label' and 'accuracy'
    """
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=figsize)
    labels = [r["label"] for r in results]
    accuracies = [r["accuracy"] for r in results]
    bars = ax.bar(labels, accuracies, color=plt.cm.tab10(np.linspace(0, 0.5, len(labels))))
    for bar, acc in zip(bars, accuracies):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{acc:.3f}", ha="center", va="bottom", fontsize=FONT_SIZE_LABEL)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("k-NN Accuracy", fontsize=FONT_SIZE_LABEL)
    ax.set_title(title, fontsize=FONT_SIZE_TITLE, weight="bold")
    ax.tick_params(labelsize=FONT_SIZE_TICK)
    plt.tight_layout()
    _save_figure_multi_format(fig, save_path.with_suffix(""))
    plt.close(fig)
    return fig


def project_embeddings(
    embeddings: dict[str, np.ndarray],
    method: str = "umap",
    n_components: int = 2,
    random_state: int = 42,
) -> tuple[np.ndarray, list[str]]:
    """
    Project elemental embeddings to n_components dimensions.

    Returns (coords, symbols) sorted by symbol.
    """
    symbols = sorted(embeddings.keys())
    mat = np.stack([embeddings[s] for s in symbols])

    if method.lower() == "pca":
        from sklearn.decomposition import PCA
        pca = PCA(n_components=n_components, random_state=random_state)
        coords = pca.fit_transform(mat)
        logger.info("PCA explained variance: %s", pca.explained_variance_ratio_)
    elif method.lower() == "umap":
        try:
            import umap
            reducer = umap.UMAP(n_components=n_components, random_state=random_state)
            coords = reducer.fit_transform(mat)
        except ImportError:
            logger.warning("umap-learn not available, falling back to t-SNE")
            method = "tsne"
    if method.lower() == "tsne":
        from sklearn.manifold import TSNE
        tsne = TSNE(n_components=n_components, random_state=random_state, perplexity=min(30, len(symbols) - 1))
        coords = tsne.fit_transform(mat)
    elif method.lower() == "mds":
        from sklearn.manifold import MDS
        mds = MDS(n_components=n_components, random_state=random_state, dissimilarity="euclidean")
        coords = mds.fit_transform(mat)

    return coords, symbols

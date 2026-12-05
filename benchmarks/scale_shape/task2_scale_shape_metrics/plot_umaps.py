#!/usr/bin/env python3
"""Generate UMAP projections of the a0- and Lc-normalised MP-20 AMD embeddings,
coloured by space group.

Usage:
    python plot_umaps.py [--results-dir DIR] [--cohort-dir DIR] [--output-dir DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import umap

_HERE = Path(__file__).resolve().parent
_DEFAULT_RESULTS = _HERE / "results"
_DEFAULT_COHORT = _HERE.parent / "task1_mp20_cohort"
_DEFAULT_OUTPUT = _HERE / "results" / "umaps"

N_NEIGHBORS = 50
MIN_DIST = 0.25
RANDOM_STATE = 42
DEDUP_ROUND_DECIMALS = 8
FIG_WIDTH = 1100
FIG_HEIGHT = 850
SIZE_MAX = 18
MARKER_OPACITY = 0.80


def load_metadata(cohort_dir: Path):
    metadata = pd.read_csv(cohort_dir / "mp20_amd_embeddings_top15_sg.csv")
    required = ["material_id", "spacegroup_number"]
    missing = [c for c in required if c not in metadata.columns]
    if missing:
        raise ValueError(f"Metadata missing required columns: {missing}")
    return metadata.reset_index(drop=True)


def load_embedding(path: Path):
    df = pd.read_csv(path)
    if "material_id" not in df.columns:
        raise ValueError(f"{path.name} missing material_id")
    amd_cols = [c for c in df.columns if c.startswith("amd_")]
    if not amd_cols:
        raise ValueError(f"No AMD columns in {path}")
    return df.reset_index(drop=True), df[amd_cols].to_numpy(dtype=np.float64)


def verify_alignment(metadata, embedding_df, name):
    if len(metadata) != len(embedding_df):
        raise ValueError(f"{name}: row count mismatch")
    if not np.array_equal(
        metadata["material_id"].astype(str).to_numpy(),
        embedding_df["material_id"].astype(str).to_numpy(),
    ):
        raise ValueError(f"{name}: material_id ordering mismatch")


def load_square_distance(path: Path, expected_n: int, name: str):
    D = np.load(path)
    if D.ndim != 2 or D.shape != (expected_n, expected_n):
        raise ValueError(f"{name} shape {D.shape}, expected ({expected_n},{expected_n})")
    if not np.allclose(D, D.T, atol=1e-6):
        raise ValueError(f"{name} not symmetric")
    if not np.allclose(np.diag(D), 0.0, atol=1e-6):
        raise ValueError(f"{name} nonzero diagonal")
    return D.astype(np.float64)


def get_unique_vector_groups(X, metadata):
    if DEDUP_ROUND_DECIMALS is None:
        n = len(X)
        return X, metadata.reset_index(drop=True).copy(), np.arange(n, dtype=int), np.ones(n, dtype=int), np.arange(n, dtype=int), {i: [i] for i in range(n)}

    X_rounded = np.round(X, decimals=DEDUP_ROUND_DECIMALS)
    _, representative_indices, inverse_indices, counts = np.unique(
        X_rounded, axis=0, return_index=True, return_inverse=True, return_counts=True)
    order = np.argsort(representative_indices)
    representative_indices_sorted = representative_indices[order]
    remap = np.empty(len(order), dtype=int)
    remap[order] = np.arange(len(order))
    group_ids = remap[inverse_indices]
    unique_counts = counts[order].astype(int)
    unique_X = X[representative_indices_sorted]
    unique_metadata = metadata.iloc[representative_indices_sorted].reset_index(drop=True).copy()
    group_members = {}
    for original_idx, gid in enumerate(group_ids):
        group_members.setdefault(int(gid), []).append(original_idx)
    return unique_X, unique_metadata, group_ids.astype(int), unique_counts, representative_indices_sorted, group_members


def build_hover_text(group_df, max_items=15):
    n = len(group_df)
    lines = [f"<b>{n} structure(s) at this point</b>"]
    cols = group_df.columns
    for _, row in group_df.head(max_items).iterrows():
        formula = row.get("pretty_formula", "NA")
        mid = row.get("material_id", "NA")
        sg = row.get("spacegroup_number", "NA")
        lines.append(f"• <i>{formula}</i> ({mid}) | SG: {sg}")
    if n > max_items:
        lines.append(f"... +{n - max_items} more")
    return "<br>".join(lines)


def save_plot(plot_df, label, out_dir: Path, n_unique, n_dupes):
    plot_df = plot_df.copy()
    plot_df["spacegroup_number"] = pd.to_numeric(plot_df["spacegroup_number"], errors="coerce")
    plot_df = plot_df.sort_values("spacegroup_number").reset_index(drop=True)
    ordered_labels = (
        plot_df.drop_duplicates("spacegroup_number")
        .sort_values("spacegroup_number")["spacegroup_label"].tolist()
    )
    plot_df["spacegroup_label"] = pd.Categorical(plot_df["spacegroup_label"], categories=ordered_labels, ordered=True)

    fig = px.scatter(
        plot_df, x="umap_1", y="umap_2", color="spacegroup_label",
        size="marker_size", size_max=SIZE_MAX, opacity=MARKER_OPACITY,
        title=f"E3 AMD UMAP | {label} normalization | {n_unique} unique ({n_dupes} dupes)",
        template="plotly_white", text="hover_text",
        category_orders={"spacegroup_label": ordered_labels},
        width=FIG_WIDTH, height=FIG_HEIGHT,
    )
    fig.update_traces(hovertemplate="%{text}<extra></extra>", mode="markers", marker=dict(line=dict(width=0)))
    fig.update_layout(xaxis_title="UMAP-1", yaxis_title="UMAP-2", legend_title_text="Space group", font=dict(size=16))

    stem = out_dir / f"fig_e3_umap_{'a0' if label == 'a0' else 'lc'}"
    fig.write_html(f"{stem}.html", include_plotlyjs="cdn")
    fig.write_image(f"{stem}.png", scale=2)
    fig.write_image(f"{stem}.pdf", scale=2)
    print(f"[DONE] Saved {stem}.{{html,png,pdf}}")


def run_branch(label, embedding_csv, distance_npy, out_dir, metadata):
    embedding_df, X = load_embedding(embedding_csv)
    verify_alignment(metadata, embedding_df, label)

    unique_X, unique_metadata, group_ids, unique_counts, rep_indices, group_members = (
        get_unique_vector_groups(X, metadata)
    )
    n_total = len(metadata)
    n_unique = len(unique_X)
    n_dupes = n_total - n_unique
    print(f"[INFO] {label}: {n_total} -> {n_unique} unique ({n_dupes} dupes)")

    D = load_square_distance(distance_npy, n_total, label)
    D_unique = D[np.ix_(rep_indices, rep_indices)]

    embedding_unique = umap.UMAP(
        n_components=2, n_neighbors=N_NEIGHBORS, min_dist=MIN_DIST,
        metric="precomputed", init="spectral", low_memory=True,
        random_state=RANDOM_STATE, transform_seed=RANDOM_STATE, verbose=True,
    ).fit_transform(D_unique)

    coords_all = embedding_unique[group_ids]
    coords_df = metadata.copy()
    coords_df["UMAP-1"] = coords_all[:, 0]
    coords_df["UMAP-2"] = coords_all[:, 1]
    coords_df["umap_group_id"] = group_ids
    coords_df["umap_group_size"] = unique_counts[group_ids]
    coords_df.to_csv(out_dir / f"fig_e3_umap_{'a0' if label == 'a0' else 'lc'}_coordinates.csv", index=False)

    plot_rows = []
    for uid in range(n_unique):
        member_idx = group_members[uid]
        group_df = metadata.iloc[member_idx].copy()
        rep = metadata.iloc[rep_indices[uid]]
        sg_num = rep["spacegroup_number"]
        sg_symbol = rep.get("spacegroup_symbol", f"SG {sg_num}")
        sg_label = f"{sg_symbol} ({sg_num})"
        plot_rows.append({
            "umap_1": float(embedding_unique[uid, 0]),
            "umap_2": float(embedding_unique[uid, 1]),
            "spacegroup_label": sg_label,
            "spacegroup_number": sg_num,
            "n_structures": len(member_idx),
            "group_size": len(member_idx),
            "hover_text": build_hover_text(group_df),
            "representative_formula": rep.get("pretty_formula", "NA"),
            "representative_id": rep["material_id"],
        })

    plot_df = pd.DataFrame(plot_rows)
    plot_df["marker_size"] = np.sqrt(plot_df["n_structures"]) + 1.0
    save_plot(plot_df, label, out_dir, n_unique, n_dupes)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", type=Path, default=_DEFAULT_RESULTS)
    p.add_argument("--cohort-dir", type=Path, default=_DEFAULT_COHORT)
    p.add_argument("--output-dir", type=Path, default=_DEFAULT_OUTPUT)
    args = p.parse_args()

    metadata = load_metadata(args.cohort_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    run_branch("a0",
               args.results_dir / "mp20_E3_amd_a0_normalized.csv",
               args.results_dir / "mp20_E3_D_a0.npy",
               args.output_dir, metadata)
    run_branch("Lc",
               args.results_dir / "mp20_E3_amd_Lc_normalized.csv",
               args.results_dir / "mp20_E3_D_Lc.npy",
               args.output_dir, metadata)


if __name__ == "__main__":
    main()

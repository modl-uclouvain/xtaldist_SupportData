#!/usr/bin/env python

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import umap


# ============================================================
# HARD-CODED PATHS
# ============================================================
AMD_NPY = Path("/globalscratch/ucl/modl/aanjum/Novelty_Analysis/MP_20_AMD_outputs/mp20_amd_embeddings.npy")
META_CSV = Path("/globalscratch/ucl/modl/aanjum/Novelty_Analysis/MP_20_AMD_outputs/mp20_metadata.csv")
OUTDIR = Path("/globalscratch/ucl/modl/aanjum/Novelty_Analysis/MP_20_AMD_outputs/umap_results")


# ============================================================
# UMAP SETTINGS
# ============================================================
USE_A0_NORMALIZATION = True   # True = a0 normalization, False = raw AMD

UMAP_METRIC = "euclidean"
UMAP_N_NEIGHBORS = 50
UMAP_MIN_DIST = 0.25
UMAP_N_COMPONENTS = 2
RANDOM_STATE = 42

SUBSAMPLE = None   # e.g. 20000 or None

# Optional: reduce the legend clutter for SG plot
TOP_N_SPACEGROUPS = None   # e.g. 20 ; None means plot all
# ============================================================


def maybe_subsample(x, df, size, seed):
    if size is None or size >= len(x):
        return x, df.copy()

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(x), size=size, replace=False)
    idx = np.sort(idx)
    return x[idx], df.iloc[idx].reset_index(drop=True)


def a0_normalize(x):
    if x.ndim != 2:
        raise ValueError(f"Expected a 2D array, got shape {x.shape}")

    a0 = x[:, 0]

    if np.any(a0 == 0):
        bad_idx = np.where(a0 == 0)[0][:10]
        raise ValueError(
            f"a0 normalization failed: AMD[0] is zero for rows {bad_idx.tolist()}"
        )

    return x / a0[:, None]


def prepare_features(x, use_a0_normalization):
    if not use_a0_normalization:
        return x

    return a0_normalize(x)


def maybe_group_spacegroups(df, top_n=None):
    df = df.copy()

    if top_n is None:
        df["spacegroup_plot"] = df["spacegroup_symbol"].astype(str)
        return df

    top_sg = df["spacegroup_symbol"].value_counts().head(top_n).index
    df["spacegroup_plot"] = df["spacegroup_symbol"].where(
        df["spacegroup_symbol"].isin(top_sg),
        other="Other"
    )
    return df


def make_plot(df, color_col, title, out_html):
    hover_cols = {
        "pretty_formula": True,
        "material_id": True,
        "spacegroup_symbol": True,
        "crystal_system": True,
        "split": True,
        "row_id": True,
        "umap_1": ":.3f",
        "umap_2": ":.3f",
    }

    fig = px.scatter(
        df,
        x="umap_1",
        y="umap_2",
        color=color_col,
        hover_data=hover_cols,
        opacity=0.8,
        title=title,
    )

    fig.update_traces(marker=dict(size=6))
    fig.update_layout(
        template="plotly_white",
        width=1100,
        height=850,
        xaxis_title="UMAP-1",
        yaxis_title="UMAP-2",
        legend_title_text=color_col.replace("_", " ").title(),
    )

    out_png = out_html.with_suffix(".png")

    fig.write_html(
        str(out_html),
        include_plotlyjs=True,
        auto_open=True,
    )

    fig.write_image(
        str(out_png),
        format="png",
        width=1100,
        height=850,
        scale=2,
        engine="kaleido",
    )


def main():
    if not AMD_NPY.exists():
        raise FileNotFoundError(f"AMD file not found: {AMD_NPY}")
    if not META_CSV.exists():
        raise FileNotFoundError(f"Metadata file not found: {META_CSV}")

    OUTDIR.mkdir(parents=True, exist_ok=True)

    x = np.load(AMD_NPY)
    meta = pd.read_csv(META_CSV)

    if x.ndim != 2:
        raise ValueError("AMD .npy must contain a 2D array.")
    if len(x) != len(meta):
        raise ValueError(f"Row mismatch: AMD has {len(x)} rows but metadata has {len(meta)} rows.")

    if x.shape[1] != 100:
        print(f"[WARN] Expected AMD length 100, found {x.shape[1]}")

    x, meta = maybe_subsample(x, meta, SUBSAMPLE, RANDOM_STATE)

    x_used = prepare_features(x, USE_A0_NORMALIZATION)

    if USE_A0_NORMALIZATION:
        print("Using a0 normalization before UMAP.")
        print(f"[INFO] First component after normalization min/max: {x_used[:,0].min():.6f}, {x_used[:,0].max():.6f}")
    else:
        print("Using raw AMD without normalization.")

    reducer = umap.UMAP(
        n_components=UMAP_N_COMPONENTS,
        n_neighbors=UMAP_N_NEIGHBORS,
        min_dist=UMAP_MIN_DIST,
        metric=UMAP_METRIC,
        init="spectral",
        low_memory=True,
        random_state=RANDOM_STATE,
        transform_seed=RANDOM_STATE,
        verbose=True,
    )

    embedding = reducer.fit_transform(x_used)

    df = meta.copy()
    df["umap_1"] = embedding[:, 0]
    df["umap_2"] = embedding[:, 1]

    df = maybe_group_spacegroups(df, TOP_N_SPACEGROUPS)

    mode_tag = "a0" if USE_A0_NORMALIZATION else "raw"

    csv_path = OUTDIR / f"mp20_umap_{mode_tag}.csv"
    reducer_path = OUTDIR / f"umap_reducer_{mode_tag}.joblib"

    df.to_csv(csv_path, index=False)
    joblib.dump(reducer, reducer_path)

    title_suffix = "a0-normalized AMD + UMAP" if USE_A0_NORMALIZATION else "Raw AMD + UMAP"

    crystal_html = OUTDIR / f"umap_crystal_system_{mode_tag}.html"
    sg_html = OUTDIR / f"umap_spacegroup_{mode_tag}.html"

    make_plot(
        df=df,
        color_col="crystal_system",
        title=f"MP_20 UMAP colored by crystal system ({title_suffix})",
        out_html=crystal_html,
    )

    make_plot(
        df=df,
        color_col="spacegroup_plot",
        title=f"MP_20 UMAP colored by space group ({title_suffix})",
        out_html=sg_html,
    )

    print("Done.")
    print(f"Saved UMAP csv: {csv_path}")
    print(f"Saved reducer: {reducer_path}")
    print(f"Saved crystal-system plot: {crystal_html}")
    print(f"Saved crystal-system PNG: {crystal_html.with_suffix('.png')}")
    print(f"Saved space-group plot: {sg_html}")
    print(f"Saved space-group PNG: {sg_html.with_suffix('.png')}")


if __name__ == "__main__":
    main()
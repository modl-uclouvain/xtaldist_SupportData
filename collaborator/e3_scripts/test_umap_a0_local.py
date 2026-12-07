#!/usr/bin/env python

import json
import numpy as np
import pandas as pd
from pathlib import Path
from pymatgen.core import Structure
from pymatgen.symmetry.groups import SpaceGroup
import sys

sys.path.insert(0, "/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/src")
from xtaldist.augmented import build_augmented
from xtaldist.amd import compute_amd
import umap
import plotly.express as px

# ============================================================
# SETTINGS
# ============================================================
JSON_PATH = Path("/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/anfal_scripts/mp_20.json")
OUTPUT_DIR = Path("/path/to/xtaldist_workspace/xtaldist_development/xtaldist-dev/anfal_scripts/test_umap_results")
N_STRUCTURES = None  # None = process all
K = 100  # Same as anfal's script
W_CHEM = 0.0  # pure geometric
RANDOM_STATE = 42

UMAP_N_NEIGHBORS = 50
UMAP_MIN_DIST = 0.25
UMAP_N_COMPONENTS = 2
UMAP_METRIC = "euclidean"

# File paths for caching
AMD_NPY_PATH = OUTPUT_DIR / "mp20_amd_embeddings.npy"
META_CSV_PATH = OUTPUT_DIR / "mp20_metadata.csv"
RECOMPUTE_AMD = False  # Set to True to force AMD recomputation
SUBSAMPLE_FOR_TEST = 1000  # Set to None for full dataset, or a number for subsampling
# ============================================================


def structure_from_json_entry(entry):
    """Build pymatgen Structure from mp_20.json entry"""
    atoms = entry["atoms"]
    lattice = atoms["lattice_mat"]
    coords = atoms["coords"]
    elements = atoms["elements"]
    cartesian = atoms.get("cartesian", False)
    
    struct = Structure(lattice, elements, coords, coords_are_cartesian=cartesian)
    return struct


def compute_amd_for_structure(struct, k, w_chem):
    """Compute AMD using xtaldist"""
    m = len(struct)
    cart = struct.cart_coords
    dummy_emb = np.zeros((m, 1))
    aug = build_augmented(cart, dummy_emb, w_chem)
    amd_vec = compute_amd(struct, aug, k=k, w_chem=w_chem)
    return amd_vec


def get_spacegroup_symbol(sg_number):
    """Get Hermann-Mauguin symbol from spacegroup number"""
    try:
        from pymatgen.symmetry.groups import SpaceGroup
        sg = SpaceGroup.from_int_number(sg_number)
        return sg.symbol
    except Exception as e:
        print(f"[WARN] Failed to get SG symbol for {sg_number}: {e}")
        return f"SG-{sg_number}"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load JSON
    print(f"[INFO] Loading {JSON_PATH}")
    with open(JSON_PATH) as f:
        data = json.load(f)
    
    print(f"[INFO] Total structures in JSON: {len(data)}")
    
    # Convert to DataFrame for easier handling
    df = pd.DataFrame(data)
    
    # Check for Ho2InAg and ZnNi2Ge
    print("\n[INFO] Checking for test structures:")
    test_formulas = ["Ho2InAg", "ZnNi2Ge", "Ca3Mg", "PmSmIr2"]
    for formula in test_formulas:
        matches = df[df["pretty_formula"] == formula]
        if len(matches) > 0:
            print(f"  Found {formula}: {len(matches)} entries")
            print(f"    IDs: {matches['id'].tolist()}")
        else:
            print(f"  {formula}: NOT FOUND")
    
    # Select structures
    if N_STRUCTURES is None:
        selected_df = df.reset_index(drop=True)
        print(f"\n[INFO] Processing ALL {len(selected_df)} structures")
    else:
        print(f"\n[INFO] Selecting {N_STRUCTURES} diverse structures by spacegroup")
        
        # Count structures per spacegroup
        sg_counts = df["spacegroup_number"].value_counts()
        print(f"[INFO] Unique spacegroups: {len(sg_counts)}")
        
        # Sample to get diverse spacegroups
        selected_indices = []
        samples_per_sg = max(1, N_STRUCTURES // len(sg_counts))
        
        for sg in sg_counts.index:
            sg_df = df[df["spacegroup_number"] == sg]
            n_to_take = min(len(sg_df), samples_per_sg)
            if n_to_take > 0:
                indices = sg_df.sample(n=n_to_take, random_state=RANDOM_STATE).index.tolist()
                selected_indices.extend(indices)
        
        # If we still need more, fill randomly
        if len(selected_indices) < N_STRUCTURES:
            remaining = N_STRUCTURES - len(selected_indices)
            available = [i for i in df.index if i not in selected_indices]
            additional = np.random.RandomState(RANDOM_STATE).choice(available, remaining, replace=False)
            selected_indices.extend(additional.tolist())
        
        # Trim to exact N_STRUCTURES
        selected_indices = selected_indices[:N_STRUCTURES]
        selected_df = df.loc[selected_indices].reset_index(drop=True)
    
    # Apply subsample for testing if requested (before AMD computation)
    if SUBSAMPLE_FOR_TEST is not None and SUBSAMPLE_FOR_TEST < len(selected_df):
        print(f"\n[INFO] Subsampling to {SUBSAMPLE_FOR_TEST} structures for testing (before AMD computation)")
        rng = np.random.RandomState(RANDOM_STATE)
        idx = rng.choice(len(selected_df), SUBSAMPLE_FOR_TEST, replace=False)
        idx = np.sort(idx)
        selected_df = selected_df.iloc[idx].reset_index(drop=True)
        print(f"[INFO] Subsampled to {len(selected_df)} structures")
    
    print(f"[INFO] Processing {len(selected_df)} structures")
    print(f"[INFO] Spacegroup distribution:")
    print(selected_df["spacegroup_number"].value_counts().head(20))
    
    # Check if AMD already computed (only if not subsampling)
    if SUBSAMPLE_FOR_TEST is None and not RECOMPUTE_AMD and AMD_NPY_PATH.exists() and META_CSV_PATH.exists():
        print(f"\n[INFO] Loading pre-computed AMD from {AMD_NPY_PATH}")
        amd_array = np.load(AMD_NPY_PATH)
        meta_df = pd.read_csv(META_CSV_PATH)
        print(f"[INFO] Loaded {len(amd_array)} AMD vectors")
    else:
        # Compute AMD
        print(f"\n[INFO] Computing AMD (k={K}, w_chem={W_CHEM})")
        amd_vectors = []
        metadata = []
        failed = []
        
        for i, row in selected_df.iterrows():
            try:
                struct = structure_from_json_entry(row)
                amd_vec = compute_amd_for_structure(struct, K, W_CHEM)
                amd_vectors.append(amd_vec)
                sg_number = int(row["spacegroup_number"])
                sg_symbol = get_spacegroup_symbol(sg_number)
                sg_label = f"{sg_symbol} ({sg_number})"
                metadata.append({
                    "row_id": i,
                    "mp_id": row["id"],
                    "pretty_formula": row["pretty_formula"],
                    "spacegroup_number": sg_number,
                    "spacegroup_symbol": sg_symbol,
                    "spacegroup_label": sg_label,
                    "amd_1": amd_vec[0],
                })
            except Exception as e:
                failed.append({
                    "row_id": i,
                    "mp_id": row["id"],
                    "pretty_formula": row["pretty_formula"],
                    "error": str(e),
                })
            
            if (i + 1) % 100 == 0:
                print(f"[INFO] Processed {i + 1}/{len(selected_df)}")
        
        print(f"[INFO] Successful: {len(amd_vectors)}, Failed: {len(failed)}")
        
        if len(amd_vectors) == 0:
            raise RuntimeError("No AMD vectors computed successfully")
        
        # Stack AMD vectors
        amd_array = np.vstack(amd_vectors)
        meta_df = pd.DataFrame(metadata)
        
        # Save to disk (only if not subsampling)
        if SUBSAMPLE_FOR_TEST is None:
            print(f"[INFO] Saving AMD to {AMD_NPY_PATH}")
            np.save(AMD_NPY_PATH, amd_array)
            print(f"[INFO] Saving metadata to {META_CSV_PATH}")
            meta_df.to_csv(META_CSV_PATH, index=False)
    
    # a0 normalization
    amd_a0 = amd_array / amd_array[:, 0][:, None]
    print(f"[INFO] After a0 normalization, first component min/max: {amd_a0[:,0].min():.6f}, {amd_a0[:,0].max():.6f}")
    
    # --- Deduplication before UMAP ---
    # Round to identify exact duplicates in AMD space
    AMD_ROUND_DECIMALS = 8
    amd_a0_rounded_str = [str(np.round(row, AMD_ROUND_DECIMALS).tolist()) for row in amd_a0]
    meta_df["amd_key"] = amd_a0_rounded_str
    
    unique_amd_keys = list(dict.fromkeys(amd_a0_rounded_str))  # preserve order
    key_to_idx = {key: i for i, key in enumerate(unique_amd_keys)}
    meta_df["unique_idx"] = meta_df["amd_key"].map(key_to_idx)
    
    # Build deduplicated AMD array (one row per unique vector)
    amd_a0_unique = np.array([amd_a0[amd_a0_rounded_str.index(k)] for k in unique_amd_keys])
    
    n_total = len(meta_df)
    n_unique = len(amd_a0_unique)
    n_dupes = n_total - n_unique
    print(f"\n[INFO] Deduplication: {n_total} total → {n_unique} unique AMD vectors ({n_dupes} duplicates)")
    
    # Group metadata by unique AMD vector
    amd_groups = meta_df.groupby("unique_idx").apply(
        lambda x: x[["pretty_formula", "mp_id", "spacegroup_label", "spacegroup_number", "amd_1"]].to_dict("records")
    ).to_dict()
    
    # UMAP on unique vectors only
    print(f"\n[INFO] Running UMAP on {n_unique} unique AMD vectors (n_neighbors={UMAP_N_NEIGHBORS}, min_dist={UMAP_MIN_DIST})")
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
    
    embedding_unique = reducer.fit_transform(amd_a0_unique)
    
    # Build plot dataframe: one row per unique AMD vector
    plot_rows = []
    for uid, key in enumerate(unique_amd_keys):
        structures = amd_groups[uid]
        n_structs = len(structures)
        
        # Hover text listing all structures at this point
        hover_lines = [f"<b>{n_structs} isogeometric structure(s) at this point</b>"]
        for s in structures[:15]:
            hover_lines.append(f"• <i>{s['pretty_formula']}</i> ({s['mp_id']}) | SG: {s['spacegroup_label']} | AMD₁: {s['amd_1']:.4f} Å")
        if n_structs > 15:
            hover_lines.append(f"  ... +{n_structs - 15} more")
        
        # Color by spacegroup of the first representative
        rep_sg_label = structures[0]["spacegroup_label"]
        rep_sg_number = structures[0]["spacegroup_number"]
        
        plot_rows.append({
            "umap_1": float(embedding_unique[uid, 0]),
            "umap_2": float(embedding_unique[uid, 1]),
            "spacegroup_label": rep_sg_label,
            "spacegroup_number": rep_sg_number,
            "n_structures": n_structs,
            "hover_text": "<br>".join(hover_lines),
            "representative_formula": structures[0]["pretty_formula"],
            "representative_id": structures[0]["mp_id"],
        })
    
    plot_df = pd.DataFrame(plot_rows)
    
    print(f"[INFO] Duplicate groups (n_structures > 1): {(plot_df['n_structures'] > 1).sum()}")
    
    # Compress marker size scale: sqrt so a point with 9 structs is 3x, not 9x
    plot_df["marker_size"] = np.sqrt(plot_df["n_structures"]) + 1  # +1 ensures single points are visible
    
    # Save results
    csv_path = OUTPUT_DIR / "test_umap_a0.csv"
    plot_df.to_csv(csv_path, index=False)
    
    # Sort plot_df by spacegroup_number so legend is ordered 1-230
    plot_df = plot_df.sort_values("spacegroup_number").reset_index(drop=True)
    # Build ordered category for legend
    ordered_labels = plot_df.drop_duplicates("spacegroup_number").sort_values("spacegroup_number")["spacegroup_label"].tolist()
    plot_df["spacegroup_label"] = pd.Categorical(plot_df["spacegroup_label"], categories=ordered_labels, ordered=True)
    
    # Plot: one marker per unique AMD vector, sized by number of structures
    fig = px.scatter(
        plot_df,
        x="umap_1",
        y="umap_2",
        color="spacegroup_label",
        size="marker_size",
        size_max=18,
        opacity=0.8,
        title=f"MP-20 UMAP | a0 normalization | {n_unique} unique AMD vectors ({n_dupes} duplicates collapsed) | k={K}",
        template="plotly_white",
        text="hover_text",
        category_orders={"spacegroup_label": ordered_labels},
    )
    
    fig.update_traces(hovertemplate="%{text}<extra></extra>", mode="markers")
    
    fig.update_layout(
        width=1100,
        height=850,
        xaxis_title="UMAP-1",
        yaxis_title="UMAP-2",
        legend_title_text="Space Group",
    )
    
    html_path = OUTPUT_DIR / "test_umap_a0.html"
    fig.write_html(str(html_path))
    
    print(f"\n[DONE] Saved results to {OUTPUT_DIR}")
    print(f"  CSV: {csv_path}")
    print(f"  HTML: {html_path}")


if __name__ == "__main__":
    main()

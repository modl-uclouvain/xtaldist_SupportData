import pandas as pd, numpy as np

base = "results/subsample_10k"

sweeps = ["sweep_A_latefusion","sweep_A2_charlength","sweep_B1_early_linf",
          "sweep_B2_early_l2l1","sweep_C1_cross_linf","sweep_C2_cross_l2l1","sweep_D_baselines"]
frames = []
for s in sweeps:
    df = pd.read_csv(f"{base}/{s}/summary_metrics_10k.csv")
    df["sweep"] = s
    frames.append(df)
all_df = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["metric","property","k"])
k10 = all_df[all_df.k==10].copy()

BASELINES = ["soap_average","xrd_pattern","gnn_chamfer","mattervial_features",
             "composition_only_global","composition_only_hull","composition_only_global_pca15","lattice_only"]
is_base = k10.metric.isin(BASELINES)
aamd = k10[~is_base].copy()
base_df = k10[is_base].copy()

with open("e6_analysis_output.txt", "w") as f:
    f.write("="*70 + "\n1. OVERALL BEST AAMD CONFIG (avg across properties)\n" + "="*70 + "\n")
    avg_by_config = aamd.groupby("metric")["knn_mae"].mean().sort_values()
    f.write(avg_by_config.head(10).to_string() + "\n...\n" + avg_by_config.tail(5).to_string() + "\n\n")

    f.write("="*70 + "\n2. BEST PER PROPERTY (AAMD only)\n" + "="*70 + "\n")
    best_per_prop = aamd.loc[aamd.groupby("property")["knn_mae"].idxmin()]
    f.write(best_per_prop[["property","metric","knn_mae"]].sort_values("property").to_string(index=False) + "\n\n")

    f.write("="*70 + "\n3. BASELINE KNN_MAE (mean across properties)\n" + "="*70 + "\n")
    f.write(base_df.groupby("metric")["knn_mae"].mean().sort_values().to_string() + "\n\n")

    f.write("="*70 + "\n4. BEST OVERALL METHOD PER PROPERTY (AAMD + baselines)\n" + "="*70 + "\n")
    best_overall = k10.loc[k10.groupby("property")["knn_mae"].idxmin()]
    f.write(best_overall[["property","metric","knn_mae"]].sort_values("property").to_string(index=False) + "\n\n")

    f.write("="*70 + "\n5. late_fusion (hull source) w_chem x norm landscape\n" + "="*70 + "\n")
    hull = k10[k10.metric.str.contains("hull", na=False)]
    lf = hull[hull.metric.str.contains("late_fusion", na=False)].copy()
    lf["w"] = lf.metric.str.extract(r"w(\d+\.\d+)").astype(float)
    lf["norm"] = lf.metric.str.extract(r"_(linf|l2|l1)_")
    lf["charlen"] = lf.metric.str.extract(r"_(none|a0|ellc)$")
    lf_none = lf[lf.charlen == "none"]
    f.write(lf_none.groupby(["w","norm"])["knn_mae"].mean().unstack().to_string() + "\n\n")

    f.write("="*70 + "\n6. matrix_fingerprint (hull) w_chem landscape\n" + "="*70 + "\n")
    mf = hull[hull.metric.str.contains("matrix_fingerprint", na=False)].copy()
    mf["w"] = mf.metric.str.extract(r"w(\d+\.\d+)").astype(float)
    f.write(mf.groupby("w")["knn_mae"].mean().sort_index().to_string() + "\n\n")

    f.write("="*70 + "\n7. Best w_chem per property (late_fusion hull linf) with property-type tag\n" + "="*70 + "\n")
    lf_linf = lf_none[lf_none.norm=="linf"]
    piv = lf_linf.pivot_table(index="property", columns="w", values="knn_mae")
    piv["best_w"] = piv.iloc[:,:6].idxmin(axis=1)
    f.write(piv["best_w"].to_string() + "\n\n")

    f.write("="*70 + "\n8. char_length (a0 vs ellc) sweep\n" + "="*70 + "\n")
    a2 = pd.read_csv(f"{base}/sweep_A2_charlength/summary_metrics_10k.csv")
    a2_k10 = a2[a2.k==10].copy()
    a2_k10["char_length"] = a2_k10.metric.str.extract(r"_(none|a0|ellc)$")
    a2_k10["base_config"] = a2_k10.metric.str.replace(r"_(none|a0|ellc)$", "", regex=True)
    piv2 = a2_k10.pivot_table(index=["property","base_config"], columns="char_length", values="knn_mae")
    f.write(piv2.to_string() + "\n\n")

    # 8b. charlength win-count summary (for main-paper Table 6)
    a2_cl = a2_k10[a2_k10.char_length.isin(["a0","ellc"])].copy()
    piv_cl = a2_cl.pivot_table(index=["property","base_config"], columns="char_length", values="knn_mae").reset_index()
    piv_cl["diff_pct"] = (piv_cl["a0"] - piv_cl["ellc"]) / piv_cl["a0"] * 100
    piv_cl["winner"] = np.where(piv_cl["diff_pct"] > 0.5, "ellc",
                        np.where(piv_cl["diff_pct"] < -0.5, "a0", "tie"))
    f.write("-"*70 + "\n8b. charlength win-count summary (0.5% threshold)\n" + "-"*70 + "\n")
    for prop in sorted(piv_cl.property.unique()):
        sub = piv_cl[piv_cl.property==prop]
        e=(sub.winner=="ellc").sum(); a=(sub.winner=="a0").sum(); t=(sub.winner=="tie").sum()
        mi=sub.diff_pct.mean()
        f.write(f"  {prop:30s}  ellc={e:2d}  a0={a:2d}  tie={t:2d}  mean_imp={mi:+.1f}%\n")
    e_tot=(piv_cl.winner=="ellc").sum(); a_tot=(piv_cl.winner=="a0").sum(); t_tot=(piv_cl.winner=="tie").sum()
    f.write(f"  {'OVERALL':30s}  ellc={e_tot:2d}  a0={a_tot:2d}  tie={t_tot:2d}  mean_imp={piv_cl.diff_pct.mean():+.1f}%\n\n")

    # 8c. LaTeX table for main paper (Table 6)
    prop_order = ["bulk_modulus_kv","magmom_oszicar","optb88vdw_bandgap","optb88vdw_total_energy"]
    prop_display = {
        "bulk_modulus_kv": r"bulk\_modulus\_kv",
        "magmom_oszicar": r"magmom\_oszicar",
        "optb88vdw_bandgap": r"optb88vdw\_bandgap",
        "optb88vdw_total_energy": r"optb88vdw\_total\_energy",
    }
    f.write("-"*70 + "\n8c. LaTeX table for main paper (Table 6)\n" + "-"*70 + "\n")
    latex_lines = [
        r"\begin{table}[H]",
        r"  \centering",
        r"  \caption{Characteristic-length ablation summary: win counts for the",
        r"  volume-per-atom scale $\ellc$ versus the bond-length scale $a_0$",
        r"  across 48 configurations (4 properties $\times$ 4 embedding sources",
        r"  $\times$ 3 norms, late fusion with $\wchem{=}0.5$).  ``$\ellc$ wins''",
        r"  counts configurations where $\ellc$ yields lower MAE by more than",
        r"  0.5\%; ties (difference below 0.5\%) are shown separately.  The mean",
        r"  improvement column averages the relative MAE reduction across all 12",
        r"  configurations per property.  The full per-configuration MAE values",
        r"  are in Supplementary Table~\ref{tab:e6_charlength_full}.}",
        r"  \label{tab:e6_charlength}",
        r"  \begin{tabular}{lcccc}",
        r"    \toprule",
        r"    Property & $\ellc$ wins & $a_0$ wins & Ties & Mean improvement \\",
        r"    \midrule",
    ]
    for prop in prop_order:
        sub = piv_cl[piv_cl.property==prop]
        e=(sub.winner=="ellc").sum(); a=(sub.winner=="a0").sum(); t=(sub.winner=="tie").sum()
        mi=sub.diff_pct.mean()
        latex_lines.append(f"    {prop_display[prop]:30s} & {e:2d}  & {a:2d} & {t:2d} & {mi:.1f}\\% \\\\")
    latex_lines.extend([
        r"    \midrule",
        f"    \\textbf{{Overall}}         & \\textbf{{{e_tot}}} & \\textbf{{{a_tot}}} & \\textbf{{{t_tot}}} & \\textbf{{{piv_cl.diff_pct.mean():.1f}\\%}} \\\\",
        r"    \bottomrule",
        r"  \end{tabular}",
        r"\end{table}",
    ])
    for line in latex_lines:
        f.write(line + "\n")
    f.write("\n")

    f.write("="*70 + "\n9. Best fusion mode per property (across all sweeps at optimal w/alpha)\n" + "="*70 + "\n")
    def get_fusion_mode(m):
        if "late_fusion" in m: return "late_fusion"
        if "matrix_fingerprint" in m: return "matrix_fingerprint"
        if "early_fusion" in m: return "early_fusion"
        if "cross_term" in m: return "cross_term"
        return "other"
    aamd["fusion_mode"] = aamd.metric.apply(get_fusion_mode)
    best_fusion = aamd.loc[aamd.groupby(["property","fusion_mode"])["knn_mae"].idxmin()]
    best_fusion_per_prop = best_fusion.loc[best_fusion.groupby("property")["knn_mae"].idxmin()]
    f.write(best_fusion_per_prop[["property","fusion_mode","metric","knn_mae"]].sort_values("property").to_string(index=False) + "\n\n")

    f.write("="*70 + "\n10. Embedding source comparison (hull vs global vs pettifor vs icsd)\n" + "="*70 + "\n")
    def get_source(m):
        for s in ["hull","global","pettifor","icsd"]:
            if f"xtaldist_{s}_" in m:
                return s
        return "other"
    aamd["source"] = aamd.metric.apply(get_source)
    print_df = aamd.groupby("source")["knn_mae"].agg(["mean","median","count"])
    f.write(print_df.to_string() + "\n\n")

    f.write("="*70 + "\n11. Config counts per sweep\n" + "="*70 + "\n")
    for s in sweeps:
        df = pd.read_csv(f"{base}/{s}/summary_metrics_10k.csv")
        f.write(f"{s}: {df.metric.nunique()} configs, {len(df)} rows\n")

print("Done, see e6_analysis_output.txt")

#!/usr/bin/env python3
"""
Phase 4 – ML Prediction Shootout
=================================
4-way machine-learning comparison for predicting single-phase vs. multi-phase
formation in experimental HEAs.

Datasets:
  1. Global Baseline  : Global Mean (μ) only          [832 features]
  2. Global Combined  : Global Mean (μ) + Std (σ)     [1664 features]
  3. Hull Baseline    : Hull Mean (μ) only             [832 features]
  4. Hull Combined    : Hull Mean (μ) + Hull Std (σ)   [1664 features]

Pipeline per dataset:
  • Stratified 80/20 split (same indices for all 4)
  • RFE(RandomForest, n_features_to_select=300, step=50) on train set
  • XGBoost final classifier on 300 RFE-selected features
  • Evaluation: ROC-AUC, Balanced Accuracy, Macro F1

For Combined datasets, feature origin (mean vs. std survival through RFE) is recorded.

Outputs:
  figures/phase4_ml_shootout.json
  figures/phase4_ml_shootout.{png,pdf}
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE))

from utils.embedding_utils import load_embeddings_h5
from utils.plotting_utils import _save_figure_multi_format

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)

DEFAULT_HEA_DB   = _HERE / "data" / "HEA_database.csv"
DEFAULT_EMB_DIR  = _HERE / "elemental_embeddings"
DEFAULT_FIGS_DIR = _HERE / "figures"

N_SELECT     = 300
RFE_STEP     = 50
RANDOM_STATE = 42


# ── Data helpers ──────────────────────────────────────────────────────────────

def _load_hea_alloys(hea_db: Path) -> pd.DataFrame:
    """
    Load HEA database, apply min-phase rule, filter to 4+ element alloys.
    Returns a DataFrame with columns: Alloy, min_phases, is_single, elements, fractions.
    """
    from pymatgen.core import Composition

    df = pd.read_csv(hea_db)
    df = df.dropna(subset=["Nb of phase", "Alloy"])
    df = df[df["Alloy"].astype(str).str.strip().str.lower() != "not specified"]

    agg = (
        df.groupby("Alloy")["Nb of phase"]
        .min()
        .reset_index()
        .rename(columns={"Nb of phase": "min_phases"})
    )
    agg["is_single"] = (agg["min_phases"] == 1).astype(int)

    rows = []
    for _, row in agg.iterrows():
        try:
            comp = Composition(row["Alloy"])
            elems = [el.symbol for el in comp.elements]
            if len(elems) < 4:
                continue
            fracs = np.array([comp.get_atomic_fraction(el) for el in comp.elements],
                             dtype=np.float64)
            rows.append({
                "Alloy":     row["Alloy"],
                "min_phases": row["min_phases"],
                "is_single":  row["is_single"],
                "elements":   elems,
                "fractions":  fracs,
            })
        except Exception:
            continue

    result = pd.DataFrame(rows)
    logger.info(
        "[HEA] Parsed %d alloys (4+ elements) | single=%d | multi=%d",
        len(result),
        int(result["is_single"].sum()),
        int((result["is_single"] == 0).sum()),
    )
    return result


def _build_matrix(
    alloy_df: pd.DataFrame,
    emb: dict[str, np.ndarray],
    feat_prefix: str,
) -> tuple[np.ndarray, list[str], list[bool]]:
    """
    Fraction-weighted mean embedding for each alloy.

    Returns:
        X        : (n_valid, d)
        feat_names: list of length d  e.g. ["mean_0", "mean_1", ...]
        valid_mask: boolean mask into alloy_df rows that were successfully built
    """
    d = len(next(iter(emb.values())))
    feat_names = [f"{feat_prefix}_{i}" for i in range(d)]

    rows_X: list[np.ndarray] = []
    valid_mask: list[bool] = []

    for _, row in alloy_df.iterrows():
        elems = row["elements"]
        fracs = row["fractions"]
        if not all(e in emb for e in elems):
            valid_mask.append(False)
            continue
        vecs  = np.stack([emb[e] for e in elems])   # (n_el, d)
        x     = (fracs[:, None] * vecs).sum(axis=0)  # weighted mean
        rows_X.append(x)
        valid_mask.append(True)

    X = np.array(rows_X, dtype=np.float64)
    return X, feat_names, valid_mask


# ── ML pipeline ───────────────────────────────────────────────────────────────

def _run_scenario(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    feat_names: list[str],
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    n_neg: int,
    n_pos: int,
) -> dict:
    """RFE + XGBoost training/evaluation for one scenario."""
    from sklearn.feature_selection import RFE
    from sklearn.ensemble import RandomForestClassifier
    from xgboost import XGBClassifier
    from sklearn.metrics import roc_auc_score, balanced_accuracy_score, f1_score

    X_tr, X_te = X[train_idx], X[test_idx]
    y_tr, y_te = y[train_idx], y[test_idx]

    # ── RFE with fast RF ──────────────────────────────────────────────────────
    logger.info("[%s] RFE: %d → %d features (step=%d) ...", name, X.shape[1], N_SELECT, RFE_STEP)
    fast_rf = RandomForestClassifier(
        n_estimators=50, max_depth=5, n_jobs=-1, random_state=RANDOM_STATE,
        class_weight="balanced",
    )
    rfe = RFE(fast_rf, n_features_to_select=N_SELECT, step=RFE_STEP)
    rfe.fit(X_tr, y_tr)
    support = rfe.get_support()

    X_tr_sel = X_tr[:, support]
    X_te_sel = X_te[:, support]
    selected_names = [fn for fn, s in zip(feat_names, support) if s]

    # ── Final XGBoost classifier ──────────────────────────────────────────────
    spw = n_neg / max(n_pos, 1)   # scale_pos_weight for imbalance
    logger.info("[%s] Training XGBoost (scale_pos_weight=%.2f) ...", name, spw)
    clf = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=spw,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        eval_metric="logloss",
        verbosity=0,
    )
    clf.fit(X_tr_sel, y_tr)

    prob_te = clf.predict_proba(X_te_sel)[:, 1]
    pred_te = (prob_te >= 0.5).astype(int)

    roc   = float(roc_auc_score(y_te, prob_te))
    bacc  = float(balanced_accuracy_score(y_te, pred_te))
    f1mac = float(f1_score(y_te, pred_te, average="macro", zero_division=0))

    logger.info(
        "[%s] ROC-AUC=%.4f  BalAcc=%.4f  F1-macro=%.4f",
        name, roc, bacc, f1mac,
    )

    result: dict = {
        "roc_auc":           roc,
        "balanced_accuracy": bacc,
        "f1_macro":          f1mac,
        "n_train":           int(len(y_tr)),
        "n_test":            int(len(y_te)),
    }

    # ── Feature origin for combined datasets ──────────────────────────────────
    half = X.shape[1] // 2
    if X.shape[1] > 832:      # combined (mean+std)
        n_mean_survived = int(support[:half].sum())
        n_std_survived  = int(support[half:].sum())
        result["feature_origin"] = {
            "mean_survived": n_mean_survived,
            "std_survived":  n_std_survived,
            "total_selected": int(support.sum()),
            "pct_from_std":  round(100 * n_std_survived / max(support.sum(), 1), 1),
        }
        logger.info(
            "[%s] Feature origin: mean=%d  std=%d  (%.1f%% from std)",
            name,
            n_mean_survived, n_std_survived,
            result["feature_origin"]["pct_from_std"],
        )

    return result, support


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Phase 4 ML shootout: 4-way embedding comparison")
    parser.add_argument("--hea-db",     type=Path, default=DEFAULT_HEA_DB)
    parser.add_argument("--emb-dir",    type=Path, default=DEFAULT_EMB_DIR)
    parser.add_argument("--figures-dir",type=Path, default=DEFAULT_FIGS_DIR)
    args = parser.parse_args()

    args.figures_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Load HEA data ──────────────────────────────────────────────────────
    if not args.hea_db.exists():
        logger.error("HEA database not found: %s", args.hea_db)
        sys.exit(1)
    alloy_df = _load_hea_alloys(args.hea_db)
    if alloy_df.empty:
        logger.error("No alloys parsed – check HEA database.")
        sys.exit(1)

    # ── 2. Load all four embedding files ─────────────────────────────────────
    emb_files = {
        "global_mean": args.emb_dir / "global_mean_embeddings.h5",
        "global_std":  args.emb_dir / "global_std_embeddings.h5",
        "hull_mean":   args.emb_dir / "hull_mean_embeddings.h5",
        "hull_std":    args.emb_dir / "hull_std_embeddings.h5",
    }
    for k, p in emb_files.items():
        if not p.exists():
            logger.error("Missing embedding file: %s", p)
            sys.exit(1)

    logger.info("Loading embeddings ...")
    emb = {k: load_embeddings_h5(p) for k, p in emb_files.items()}

    # ── 3. Build all four feature matrices ────────────────────────────────────
    # We first restrict to alloys where ALL four embedding types have full coverage,
    # so all 4 matrices share identical rows and the comparison is perfectly fair.

    # Build individual matrices and track per-embedding valid masks
    Xg_mean, fn_mean, mask_gm = _build_matrix(alloy_df, emb["global_mean"], "mean")
    Xg_std,  fn_std,  mask_gs = _build_matrix(alloy_df, emb["global_std"],  "std")
    Xh_mean, _,       mask_hm = _build_matrix(alloy_df, emb["hull_mean"],   "mean")
    Xh_std,  _,       mask_hs = _build_matrix(alloy_df, emb["hull_std"],    "std")

    # Rows valid across ALL four embeddings
    mask_all = (
        np.array(mask_gm) &
        np.array(mask_gs) &
        np.array(mask_hm) &
        np.array(mask_hs)
    )

    # Re-index into full alloy_df rows to get shared y
    y_full = alloy_df["is_single"].values

    # Rebuild matrices on the shared subset to ensure alignment
    alloy_shared = alloy_df[mask_all].reset_index(drop=True)
    logger.info("[ML] Shared alloys (all 4 emb types): %d", len(alloy_shared))

    Xgm, fn_mean, _ = _build_matrix(alloy_shared, emb["global_mean"], "mean")
    Xgs, fn_std,  _ = _build_matrix(alloy_shared, emb["global_std"],  "std")
    Xhm, _,       _ = _build_matrix(alloy_shared, emb["hull_mean"],   "mean")
    Xhs, _,       _ = _build_matrix(alloy_shared, emb["hull_std"],    "std")

    y = alloy_shared["is_single"].values
    n_pos = int(y.sum())
    n_neg = int((y == 0).sum())
    logger.info("[ML] Labels: single=%d  multi=%d", n_pos, n_neg)

    # Combined matrices: mean features first, then std features
    fn_combined = fn_mean + fn_std
    Xgc = np.hstack([Xgm, Xgs])
    Xhc = np.hstack([Xhm, Xhs])

    DATASETS = [
        ("Global Baseline",  Xgm, fn_mean),
        ("Global Combined",  Xgc, fn_combined),
        ("Hull Baseline",    Xhm, fn_mean),
        ("Hull Combined",    Xhc, fn_combined),
    ]

    # ── 4. Shared stratified train/test split ─────────────────────────────────
    from sklearn.model_selection import StratifiedShuffleSplit
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train_idx, test_idx = next(sss.split(Xgm, y))
    logger.info(
        "[ML] Train=%d  Test=%d  (split indices shared across all 4 scenarios)",
        len(train_idx), len(test_idx),
    )

    # ── 5. Run all four scenarios ─────────────────────────────────────────────
    results: dict[str, dict] = {}
    supports: dict[str, np.ndarray] = {}
    for name, X, feat_names in DATASETS:
        results[name], supports[name] = _run_scenario(
            name, X, y, feat_names, train_idx, test_idx, n_neg, n_pos
        )

    # ── 5b. Feature sweep: 300 → 50 in steps of 10 ───────────────────────────
    sweep_results: dict[str, list[dict]] = {}
    for name, X, feat_names in DATASETS:
        sweep_results[name] = _run_feature_sweep(
            name, X, y, feat_names, train_idx, test_idx,
            supports[name], n_neg, n_pos,
        )

    # ── 6. Interpretation flags ───────────────────────────────────────────────
    p1_victory = results["Hull Baseline"]["roc_auc"] > results["Global Baseline"]["roc_auc"]
    p4_victory = results["Hull Combined"]["roc_auc"] > results["Hull Baseline"]["roc_auc"]
    std_survived = results.get("Hull Combined", {}).get("feature_origin", {}).get("std_survived", 0)

    summary = {
        "n_alloys":       int(len(alloy_shared)),
        "n_single_phase": n_pos,
        "n_multi_phase":  n_neg,
        "n_train":        int(len(train_idx)),
        "n_test":         int(len(test_idx)),
        "random_state":   RANDOM_STATE,
        "n_features_selected": N_SELECT,
        "phase1_2_victory": {
            "description": "Hull Baseline ROC-AUC > Global Baseline ROC-AUC",
            "result": bool(p1_victory),
            "global_baseline_roc": results["Global Baseline"]["roc_auc"],
            "hull_baseline_roc":   results["Hull Baseline"]["roc_auc"],
            "delta_roc": round(
                results["Hull Baseline"]["roc_auc"] - results["Global Baseline"]["roc_auc"], 4
            ),
        },
        "phase4_victory": {
            "description": "Hull Combined ROC-AUC > Hull Baseline AND std features survive RFE",
            "roc_improvement": bool(p4_victory),
            "std_features_survived": std_survived,
            "std_pct": results.get("Hull Combined", {}).get("feature_origin", {}).get("pct_from_std", 0),
            "result": bool(p4_victory and std_survived >= 50),
        },
        "scenarios": results,
        "feature_sweep": sweep_results,
    }

    # ── 7. Save JSON ──────────────────────────────────────────────────────────
    out_json = args.figures_dir / "phase4_ml_shootout.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    logger.info("Results saved → %s", out_json)

    # ── 8. Figure: grouped bar + feature origin ───────────────────────────────
    _make_figure(summary, args.figures_dir)

    # ── 8b. Sweep figure ─────────────────────────────────────────────────────
    _make_sweep_figure(sweep_results, args.figures_dir)

    # ── 9. Console summary ────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("SHOOTOUT SUMMARY")
    logger.info("=" * 60)
    for name, res in results.items():
        fo = res.get("feature_origin", {})
        fo_str = f"  | mean={fo.get('mean_survived','-')} std={fo.get('std_survived','-')}" if fo else ""
        logger.info(
            "%-22s  AUC=%.4f  BalAcc=%.4f  F1=%.4f%s",
            name, res["roc_auc"], res["balanced_accuracy"], res["f1_macro"], fo_str,
        )
    logger.info("-" * 60)
    logger.info("Phase 1/2 victory (hull>global baseline): %s", "YES ✓" if p1_victory else "no ✗")
    logger.info("Phase 4 victory   (std features matter) : %s", "YES ✓" if summary["phase4_victory"]["result"] else "no ✗")
    logger.info("Phase 4 ML shootout complete.")


def _make_figure(summary: dict, figures_dir: Path):
    scenarios = summary["scenarios"]
    names     = list(scenarios.keys())
    short     = ["Global\nBase", "Global\nComb.", "Hull\nBase", "Hull\nComb."]
    colors    = ["#3498db", "#1a6fa8", "#e67e22", "#c0392b"]

    metrics   = ["roc_auc", "balanced_accuracy", "f1_macro"]
    mlabels   = ["ROC-AUC", "Balanced Accuracy", "Macro F1"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    x = np.arange(len(names))
    width = 0.55

    for ax, metric, mlabel in zip(axes, metrics, mlabels):
        vals = [scenarios[n][metric] for n in names]
        bars = ax.bar(x, vals, width=width, color=colors, edgecolor="black", linewidth=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels(short, fontsize=10)
        ax.set_ylabel(mlabel, fontsize=11)
        ax.set_title(mlabel, fontsize=12, fontweight="bold")
        ax.set_ylim(0, 1.05)
        ax.axhline(0.5, color="gray", linewidth=0.8, linestyle="--", alpha=0.6, label="Random (0.5)")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3, axis="y")
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2, v + 0.012,
                f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold",
            )

        # Highlight best
        best_i = int(np.argmax(vals))
        bars[best_i].set_edgecolor("gold")
        bars[best_i].set_linewidth(2.5)

    # Build title lines
    p1 = summary["phase1_2_victory"]
    p4 = summary["phase4_victory"]
    p1_sym = "✓" if p1["result"] else "✗"
    p4_sym = "✓" if p4["result"] else "✗"

    # Feature origin inset as text box on last axis
    fo_hc = summary["scenarios"].get("Hull Combined", {}).get("feature_origin", {})
    fo_gc = summary["scenarios"].get("Global Combined", {}).get("feature_origin", {})
    fo_lines = []
    if fo_gc:
        fo_lines.append(f"Global Combined (RFE 300):")
        fo_lines.append(f"  mean={fo_gc.get('mean_survived','-')}  std={fo_gc.get('std_survived','-')}  ({fo_gc.get('pct_from_std',0):.1f}% std)")
    if fo_hc:
        fo_lines.append(f"Hull Combined (RFE 300):")
        fo_lines.append(f"  mean={fo_hc.get('mean_survived','-')}  std={fo_hc.get('std_survived','-')}  ({fo_hc.get('pct_from_std',0):.1f}% std)")

    if fo_lines:
        axes[2].text(
            0.01, 0.01, "\n".join(fo_lines),
            transform=axes[2].transAxes,
            fontsize=8, va="bottom", ha="left",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow", alpha=0.85),
        )

    fig.suptitle(
        f"HEA Phase Prediction – 4-Way Embedding Shootout\n"
        f"Phase 1/2 Victory (Hull>Global Baseline): {p1_sym}  Δ AUC={p1['delta_roc']:+.4f}   |   "
        f"Phase 4 Victory (std adds signal): {p4_sym}  std survived={p4['std_features_survived']}/300",
        fontsize=12, fontweight="bold",
    )
    plt.tight_layout()
    _save_figure_multi_format(fig, figures_dir / "phase4_ml_shootout")
    plt.close(fig)
    logger.info("Figure saved → %s", figures_dir / "phase4_ml_shootout")


# ── Feature sweep ────────────────────────────────────────────────────────────

def _run_feature_sweep(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    feat_names: list[str],
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    support_300: np.ndarray,
    n_neg: int,
    n_pos: int,
    step: int = 10,
    min_features: int = 50,
) -> list[dict]:
    """
    Starting from the 300 RFE-selected features, progressively eliminate
    features in steps of `step` down to `min_features`, evaluating XGBoost
    at each checkpoint.

    For combined datasets (1664 original features) also tracks how many
    surviving features at each checkpoint originate from mean vs std vectors.
    The key question: as we force fewer features, does σ become *more*
    proportionally represented (i.e. it is more informative per feature)?
    """
    from sklearn.feature_selection import RFE
    from sklearn.ensemble import RandomForestClassifier
    from xgboost import XGBClassifier
    from sklearn.metrics import roc_auc_score, balanced_accuracy_score, f1_score

    orig_indices = np.where(support_300)[0]   # column indices of the 300 selected features
    n_orig_feats = X.shape[1]
    is_combined  = n_orig_feats > 832          # True for Global/Hull Combined
    half         = n_orig_feats // 2           # 832 boundary between mean and std

    X_300    = X[:, support_300]
    X_tr_300 = X_300[train_idx]
    X_te_300 = X_300[test_idx]
    y_tr     = y[train_idx]
    y_te     = y[test_idx]

    # Single RFE pass over the 300-feature subspace to obtain a full ranking
    logger.info("[%s] Sweep RFE: 300 → %d step=%d ...", name, min_features, step)
    fast_rf = RandomForestClassifier(
        n_estimators=50, max_depth=5, n_jobs=-1, random_state=RANDOM_STATE,
        class_weight="balanced",
    )
    rfe_sweep = RFE(fast_rf, n_features_to_select=min_features, step=step)
    rfe_sweep.fit(X_tr_300, y_tr)
    # ranking_[i]: 1 = survived (best), higher = eliminated earlier (worst)
    ranking = rfe_sweep.ranking_

    spw = n_neg / max(n_pos, 1)
    sweep_out: list[dict] = []

    for k in range(300, min_features - 1, -step):
        # Top-k features = those with smallest ranking values
        top_k_local = np.argsort(ranking)[:k]   # indices into the 300-feature subspace

        X_tr_k = X_tr_300[:, top_k_local]
        X_te_k = X_te_300[:, top_k_local]

        clf = XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8,
            scale_pos_weight=spw, n_jobs=-1, random_state=RANDOM_STATE,
            eval_metric="logloss", verbosity=0,
        )
        clf.fit(X_tr_k, y_tr)

        prob = clf.predict_proba(X_te_k)[:, 1]
        pred = (prob >= 0.5).astype(int)

        entry: dict = {
            "n_features":        k,
            "roc_auc":           float(roc_auc_score(y_te, prob)),
            "balanced_accuracy": float(balanced_accuracy_score(y_te, pred)),
            "f1_macro":          float(f1_score(y_te, pred, average="macro", zero_division=0)),
        }

        if is_combined:
            orig_selected = orig_indices[top_k_local]
            n_mean = int((orig_selected < half).sum())
            n_std  = int((orig_selected >= half).sum())
            entry["mean_survived"] = n_mean
            entry["std_survived"]  = n_std
            entry["pct_from_std"]  = round(100.0 * n_std / max(k, 1), 1)

        sweep_out.append(entry)
        logger.info(
            "[%s] sweep k=%3d  AUC=%.4f%s",
            name, k, entry["roc_auc"],
            f"  std%={entry['pct_from_std']:.1f}" if is_combined else "",
        )

    return sweep_out


def _make_sweep_figure(sweep_results: dict[str, list[dict]], figures_dir: Path):
    """
    Two-panel figure:
      Top   : ROC-AUC vs n_features for all 4 scenarios.
      Bottom: % of surviving features from σ vectors vs n_features
              (combined datasets only).  A rising curve means σ is more
              informative-per-feature than μ and survives aggressive pruning.
    """
    colors = {
        "Global Baseline": "#3498db",
        "Global Combined": "#1a6fa8",
        "Hull Baseline":   "#e67e22",
        "Hull Combined":   "#c0392b",
    }
    styles = {
        "Global Baseline": ("--", "^"),
        "Global Combined": ("-",  "o"),
        "Hull Baseline":   ("--", "s"),
        "Hull Combined":   ("-",  "D"),
    }

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 9))

    for name, entries in sweep_results.items():
        ks  = [e["n_features"] for e in entries]
        auc = [e["roc_auc"]    for e in entries]
        ls, mk = styles[name]
        ax1.plot(ks, auc, marker=mk, markersize=5, linestyle=ls,
                 color=colors[name], label=name, linewidth=1.8)

    ax1.set_ylabel("ROC-AUC", fontsize=12)
    ax1.set_title("ROC-AUC vs. Number of Features (sweep 300 → 50)",
                  fontsize=12, fontweight="bold")
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.35)
    ax1.set_xlim(0, 310)
    ax1.set_xlabel("Number of Selected Features", fontsize=11)

    for name in ["Global Combined", "Hull Combined"]:
        if name not in sweep_results:
            continue
        entries = sweep_results[name]
        ks   = [e["n_features"]           for e in entries]
        pcts = [e.get("pct_from_std", 0)  for e in entries]
        ls, mk = styles[name]
        ax2.plot(ks, pcts, marker=mk, markersize=5, linestyle=ls,
                 color=colors[name], label=name, linewidth=1.8)

    ax2.axhline(50, color="gray", linewidth=1.2, linestyle=":",
                label="50% baseline (equal split)")
    ax2.set_ylabel("% Features from σ Vectors", fontsize=12)
    ax2.set_xlabel("Number of Selected Features", fontsize=12)
    ax2.set_title(
        "Feature Origin: σ Survival Rate  "
        "(↑ as k↓ = σ more informative per feature than μ)",
        fontsize=12, fontweight="bold",
    )
    ax2.legend(fontsize=9)
    ax2.set_ylim(0, 100)
    ax2.set_xlim(0, 310)
    ax2.grid(True, alpha=0.35)

    fig.suptitle(
        "Feature Count Sweep: Stability & Origin of Embedding Contributions",
        fontsize=13, fontweight="bold",
    )
    plt.tight_layout()
    _save_figure_multi_format(fig, figures_dir / "phase4_ml_sweep")
    plt.close(fig)
    logger.info("Sweep figure saved → %s", figures_dir / "phase4_ml_sweep")


if __name__ == "__main__":
    main()

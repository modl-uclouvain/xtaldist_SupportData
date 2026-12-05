#!/usr/bin/env python3
"""Minimal import tests for the reconciled repo structure."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCHMARKS_JARVIS = REPO_ROOT / "benchmarks" / "jarvis"
XTALDIST_SRC = REPO_ROOT / "src"

sys.path.insert(0, str(XTALDIST_SRC))
sys.path.insert(0, str(BENCHMARKS_JARVIS))

passed = 0
failed = 0

def test(name, func):
    global passed, failed
    try:
        func()
        print(f"  PASS: {name}")
        passed += 1
    except Exception as e:
        print(f"  FAIL: {name} — {e}")
        failed += 1

print("=== 1. Core package imports (xtaldist.evaluation.*) ===")

def test_core_distance_utils():
    from xtaldist.evaluation.distance_utils import (
        compute_xtaldist_distance_matrix,
        compute_chamfer_distance_matrix,
        compute_euclidean_distance_matrix,
        compute_xtaldist_dynamic_distance_matrix,
    )
test("xtaldist.evaluation.distance_utils", test_core_distance_utils)

def test_core_local_metrics():
    from xtaldist.evaluation.local_metrics import (
        knn_regression_error,
        cluster_purity,
        global_silhouette_score,
        intra_inter_distance_ratio,
        global_monotonicity,
        morans_i,
        neighborhood_variance,
        hubness_skewness,
        _spg_to_crystal_system,
        _get_k_nearest_neighbors,
    )
test("xtaldist.evaluation.local_metrics (all functions)", test_core_local_metrics)

def test_core_umap_utils():
    from xtaldist.evaluation.umap_utils import compute_umap, plot_umap_colored
test("xtaldist.evaluation.umap_utils", test_core_umap_utils)

print()
print("=== 2. benchmarks/jarvis/jarvis_evaluation.py ===")

def test_jarvis_evaluation():
    from jarvis_evaluation import (
        JARVIS_PROPERTIES,
        load_jarvis_data,
        load_static_embeddings,
        load_baselines,
    )
    assert len(JARVIS_PROPERTIES) == 29, f"Expected 29 properties, got {len(JARVIS_PROPERTIES)}"
test("jarvis_evaluation imports + JARVIS_PROPERTIES count", test_jarvis_evaluation)

print()
print("=== 3. benchmarks/jarvis/jarvis_utils/ ===")

def test_jarvis_utils_distance():
    from jarvis_utils.distance_utils import (
        build_geometry_and_chem_caches,
        sweep_late_fusion_matrices,
        sweep_matrix_fingerprint_matrices,
        build_candidate_buffers,
        sweep_cross_term_matrices,
        sweep_early_fusion_matrices,
        compute_euclidean_distance_matrix,
        compute_chamfer_distance_matrix,
    )
test("jarvis_utils.distance_utils (sweep functions)", test_jarvis_utils_distance)

def test_jarvis_utils_stats():
    from jarvis_utils.stats import bootstrap_ci, paired_wilcoxon, per_structure_knn_residuals
test("jarvis_utils.stats", test_jarvis_utils_stats)

def test_jarvis_utils_sampling():
    from jarvis_utils.sampling import stratified_sample
test("jarvis_utils.sampling", test_jarvis_utils_sampling)

def test_jarvis_utils_geometry_cache():
    from jarvis_utils.geometry_cache import recommended_alpha_values
test("jarvis_utils.geometry_cache", test_jarvis_utils_geometry_cache)

def test_jarvis_utils_baselines():
    from jarvis_utils.coulomb_baseline import compute_coulomb_features
    from jarvis_utils.soap_baseline import compute_soap_average_features
    from jarvis_utils.xrd_baseline import compute_xrd_distance_matrix
test("jarvis_utils baselines", test_jarvis_utils_baselines)

print()
print("=== 4. No duplicate local_metrics/umap_utils in jarvis_utils ===")

def test_no_duplicate_local_metrics():
    import importlib
    try:
        importlib.import_module("jarvis_utils.local_metrics")
        raise AssertionError("jarvis_utils.local_metrics should NOT exist")
    except ModuleNotFoundError:
        pass  # expected
test("jarvis_utils.local_metrics removed", test_no_duplicate_local_metrics)

def test_no_duplicate_umap_utils():
    import importlib
    try:
        importlib.import_module("jarvis_utils.umap_utils")
        raise AssertionError("jarvis_utils.umap_utils should NOT exist")
    except ModuleNotFoundError:
        pass  # expected
test("jarvis_utils.umap_utils removed", test_no_duplicate_umap_utils)

print()
print("=== 5. Sweep scripts parse and resolve imports ===")

def test_run_e6_sweep_imports():
    # Simulate what run_e6_sweep_10k.py does
    from jarvis_evaluation import (
        JARVIS_PROPERTIES, load_jarvis_data, load_static_embeddings, load_baselines,
    )
    from jarvis_utils.distance_utils import (
        build_geometry_and_chem_caches,
        sweep_late_fusion_matrices,
        sweep_matrix_fingerprint_matrices,
        build_candidate_buffers,
        sweep_cross_term_matrices,
        sweep_early_fusion_matrices,
        compute_euclidean_distance_matrix,
        compute_chamfer_distance_matrix,
    )
    from xtaldist.evaluation.local_metrics import (
        knn_regression_error, morans_i, neighborhood_variance, global_monotonicity,
    )
    from jarvis_utils.stats import bootstrap_ci, paired_wilcoxon, per_structure_knn_residuals
    from jarvis_utils.geometry_cache import recommended_alpha_values
test("run_e6_sweep_10k.py import chain", test_run_e6_sweep_imports)

def test_run_e6_wilcoxon_imports():
    from jarvis_evaluation import (
        JARVIS_PROPERTIES, load_jarvis_data, load_static_embeddings, load_baselines,
    )
    from jarvis_utils.distance_utils import (
        build_geometry_and_chem_caches,
        sweep_late_fusion_matrices,
        sweep_matrix_fingerprint_matrices,
        build_candidate_buffers,
        sweep_cross_term_matrices,
        sweep_early_fusion_matrices,
        compute_euclidean_distance_matrix,
        compute_chamfer_distance_matrix,
    )
    from xtaldist.evaluation.local_metrics import _get_k_nearest_neighbors
    from jarvis_utils.stats import paired_wilcoxon
    from jarvis_utils.geometry_cache import recommended_alpha_values
test("run_e6_wilcoxon.py import chain", test_run_e6_wilcoxon_imports)

print()
print("=== 6. Functional smoke tests ===")

def test_knn_regression_error():
    import numpy as np
    from xtaldist.evaluation.local_metrics import knn_regression_error
    dm = np.array([[0, 1, 2], [1, 0, 1], [2, 1, 0]], dtype=float)
    props = np.array([1.0, 2.0, 3.0])
    mae, rmse = knn_regression_error(dm, props, k=1)
    assert mae >= 0, f"MAE should be non-negative, got {mae}"
test("knn_regression_error smoke test", test_knn_regression_error)

def test_cluster_purity():
    import numpy as np
    from xtaldist.evaluation.local_metrics import cluster_purity
    dm = np.array([[0, 1, 2], [1, 0, 1], [2, 1, 0]], dtype=float)
    cats = np.array([0, 0, 1])
    purity = cluster_purity(dm, cats, k=1)
    assert 0 <= purity <= 1, f"Purity should be in [0,1], got {purity}"
test("cluster_purity smoke test", test_cluster_purity)

def test_silhouette():
    import numpy as np
    from xtaldist.evaluation.local_metrics import global_silhouette_score
    dm = np.array([[0, 1, 2], [1, 0, 1], [2, 1, 0]], dtype=float)
    cats = np.array([0, 0, 1])
    score = global_silhouette_score(dm, cats)
    assert -1 <= score <= 1, f"Silhouette should be in [-1,1], got {score}"
test("global_silhouette_score smoke test", test_silhouette)

def test_intra_inter():
    import numpy as np
    from xtaldist.evaluation.local_metrics import intra_inter_distance_ratio
    dm = np.array([[0, 1, 2], [1, 0, 1], [2, 1, 0]], dtype=float)
    cats = np.array([0, 0, 1])
    ratio = intra_inter_distance_ratio(dm, cats)
    assert ratio >= 0, f"Ratio should be non-negative, got {ratio}"
test("intra_inter_distance_ratio smoke test", test_intra_inter)

print()
print(f"=== Results: {passed} passed, {failed} failed ===")
sys.exit(1 if failed else 0)

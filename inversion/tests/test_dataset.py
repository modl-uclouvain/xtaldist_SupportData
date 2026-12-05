"""Tests for AlexandriaDataset with new cache keys (amd_lat, lattice_params)."""

import sys
from pathlib import Path
import numpy as np
import pytest
import torch

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "common"))


ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from alexandria_dataset import AlexandriaDataset, collate_fn


@pytest.fixture
def dummy_parquet(tmp_path):
    """Create a tiny Parquet file with one dummy structure."""
    try:
        import pandas as pd
    except ImportError:
        pytest.skip("pandas not installed")
    try:
        import pyarrow
    except ImportError:
        pytest.skip("pyarrow not installed")

    cell = [np.array([5.0, 0.0, 0.0]), np.array([0.0, 5.0, 0.0]), np.array([0.0, 0.0, 5.0])]
    positions = [np.array([0.0, 0.0, 0.0]), np.array([2.5, 2.5, 2.5])]
    atomic_numbers = [3, 3]

    df = pd.DataFrame({
        "cell": [cell],
        "positions": [positions],
        "atomic_numbers": [atomic_numbers],
        "material_id": ["test"],
    })
    path = tmp_path / "test.parquet"
    df.to_parquet(path, index=False)
    return path


def test_dataset_new_keys(dummy_parquet, tmp_path):
    """The dataset should return amd_lat and lattice_params keys."""
    dataset = AlexandriaDataset(
        str(dummy_parquet),
        n_samples=1,
        k=20,
        k_lat=20,
        chem_dim=3,
        n_workers=1,
    )
    sample = dataset[0]
    assert "amd_lat" in sample
    assert "lattice_params" in sample
    assert sample["amd_lat"].shape == (20,)
    assert sample["lattice_params"].shape == (6,)


def test_collate_fn_new_keys(dummy_parquet, tmp_path):
    """collate_fn should batch amd_lat and lattice_params."""
    dataset = AlexandriaDataset(
        str(dummy_parquet),
        n_samples=1,
        k=20,
        k_lat=20,
        chem_dim=3,
        n_workers=1,
    )
    batch = collate_fn([dataset[0]])
    assert batch["amd_lat"].shape == (1, 20)
    assert batch["lattice_params"].shape == (1, 6)
    assert isinstance(batch["amd_lat"], torch.Tensor)
    assert isinstance(batch["lattice_params"], torch.Tensor)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

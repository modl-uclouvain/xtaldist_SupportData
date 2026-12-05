"""Tests that the DiscreteProfiler model accepts lattice_params instead of niggli_params."""

import sys
from pathlib import Path
import numpy as np
import torch
import pytest

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "common"))


ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from model import create_model, DiscreteProfiler


def test_model_forward_lattice_params():
    """Forward pass with r_vector + lattice_params should produce all heads."""
    model = create_model(seq_len=200, chem_dim=3, k=200, k_lat=200)
    batch_size = 4
    r_vector = torch.randn(batch_size, 200 + 200 + 200 + 2)  # 2k + k_lat + 2
    lattice_params = torch.randn(batch_size, 6)

    outputs = model(r_vector, lattice_params)
    assert "logits_count" in outputs
    assert "logits_sg" in outputs
    assert "wyckoff_pred" in outputs
    assert "occupation_pred" in outputs
    assert "chem_pred" in outputs
    assert outputs["chem_pred"].shape == (batch_size, 27, 3)


def test_lattice_proj_exists():
    """The model should have lattice_proj, not niggli_proj."""
    model = create_model(seq_len=200)
    assert hasattr(model, "lattice_proj")
    assert not hasattr(model, "niggli_proj")


def test_compute_loss():
    """Sanity check that compute_loss works with the new outputs."""
    model = create_model(seq_len=200, chem_dim=3, k=200, k_lat=200)
    batch_size = 4
    outputs = model(
        torch.randn(batch_size, 200 + 200 + 200 + 2),  # r_vector
        torch.randn(batch_size, 6),  # lattice_params
    )
    count_true = torch.randint(1, 20, (batch_size,))
    sg_true = torch.randint(1, 230, (batch_size,))
    wyckoff_true = torch.randint(0, 5, (batch_size, 27)).float()
    chem_true = torch.randn(batch_size, 27, 3)
    wyckoff_mask = (wyckoff_true > 0).float()
    losses = model.compute_loss(
        outputs, count_true, sg_true, wyckoff_true, chem_true, wyckoff_mask
    )
    assert "loss_total" in losses
    assert losses["loss_total"].item() >= 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

"""Tests for dynamics/neural_sde.py and dynamics/trainer.py."""
import numpy as np
import torch

from scrna_dynamics.dynamics.neural_sde import CellDynamicsSDE
from scrna_dynamics.dynamics.trainer import train_neural_sde
from scrna_dynamics.utils.config import NeuralSDEConfig


def test_drift_output_shape():
    config = NeuralSDEConfig(hidden_dim=16, n_layers=2)
    sde = CellDynamicsSDE(state_dim=4, config=config)

    y = torch.randn(10, 4)
    t = torch.tensor(0.5)

    drift = sde.f(t, y)
    assert drift.shape == (10, 4)


def test_diffusion_output_is_positive():
    """g_theta must stay strictly positive (softplus + epsilon) - a
    negative or zero diffusion term is not a valid SDE."""
    config = NeuralSDEConfig(hidden_dim=16, n_layers=2)
    sde = CellDynamicsSDE(state_dim=4, config=config)

    y = torch.randn(20, 4)
    t = torch.tensor(0.0)

    diffusion = sde.g(t, y)
    assert torch.all(diffusion > 0)


def test_train_neural_sde_runs_and_returns_model():
    """Smoke test: training for a few epochs on tiny toy data shouldn't
    crash and should return a usable model."""
    rng = np.random.default_rng(0)
    source = rng.normal(0, 0.5, size=(30, 2)).astype(np.float32)
    target = rng.normal(2, 0.5, size=(30, 2)).astype(np.float32)

    config = NeuralSDEConfig(n_epochs=2, hidden_dim=8, batch_size=16, device="cpu")
    model = train_neural_sde(source, target, config)

    assert isinstance(model, CellDynamicsSDE)


def test_trained_model_drift_is_finite():
    rng = np.random.default_rng(1)
    source = rng.normal(0, 0.5, size=(30, 2)).astype(np.float32)
    target = rng.normal(2, 0.5, size=(30, 2)).astype(np.float32)

    config = NeuralSDEConfig(n_epochs=2, hidden_dim=8, batch_size=16, device="cpu")
    model = train_neural_sde(source, target, config)

    y = torch.randn(5, 2)
    drift = model.f(torch.tensor(0.5), y)
    assert torch.all(torch.isfinite(drift))
"""
Phase 4 - Neural SDE.

dX_t = f_theta(X_t, t) dt + g_theta(X_t, t) dW_t

f_theta (drift) and g_theta (diffusion) are small MLPs. torchsde integrates
this forward and backpropagates through the solver via the adjoint
sensitivity method (sdeint_adjoint), so memory cost doesn't scale with the
number of solver steps - required once you're training on many long
trajectories at big-data scale.
"""
import torch
import torch.nn as nn

from scrna_dynamics.utils.config import NeuralSDEConfig


def _make_mlp(input_dim: int, hidden_dim: int, output_dim: int, n_layers: int) -> nn.Sequential:
    layers = [nn.Linear(input_dim, hidden_dim), nn.SiLU()]
    for _ in range(n_layers - 1):
        layers += [nn.Linear(hidden_dim, hidden_dim), nn.SiLU()]
    layers += [nn.Linear(hidden_dim, output_dim)]
    return nn.Sequential(*layers)


class CellDynamicsSDE(nn.Module):
    """torchsde-compatible SDE with learned drift and diagonal diffusion."""

    noise_type = "diagonal"
    sde_type = "ito"

    def __init__(self, state_dim: int, config: NeuralSDEConfig):
        super().__init__()
        self.state_dim = state_dim
        # +1 input dim for time, concatenated in f/g below
        self.drift_net = _make_mlp(state_dim + 1, config.hidden_dim, state_dim, config.n_layers)
        self.diffusion_net = _make_mlp(state_dim + 1, config.hidden_dim, state_dim, config.n_layers)

    def f(self, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Drift term f_theta(X_t, t) - the learned 'Waddington landscape' gradient."""
        t_expand = t.expand(y.shape[0], 1)
        return self.drift_net(torch.cat([y, t_expand], dim=-1))

    def g(self, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Diagonal diffusion term g_theta(X_t, t), kept positive via softplus."""
        t_expand = t.expand(y.shape[0], 1)
        raw = self.diffusion_net(torch.cat([y, t_expand], dim=-1))
        return torch.nn.functional.softplus(raw) + 1e-4
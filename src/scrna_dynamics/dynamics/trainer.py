"""
Phase 4 - Neural SDE training.

Trains CellDynamicsSDE so that simulated trajectories match the OT-derived
pseudotime couplings: starting from source-timepoint cells, the SDE's
marginal distribution at t1 should match the target-timepoint population
implied by the transport coupling. Loss is a Sinkhorn/Wasserstein distance
between simulated and real marginals at each observed timepoint.
"""
import torch
import torchsde
import numpy as np

from scrna_dynamics.dynamics.neural_sde import CellDynamicsSDE
from scrna_dynamics.utils.config import NeuralSDEConfig


def _sinkhorn_loss(pred: torch.Tensor, target: torch.Tensor, epsilon: float = 0.05) -> torch.Tensor:
    """Lightweight entropic OT distance used purely as a training loss
    (not the pipeline's main OT stage - just a differentiable way to
    compare two point clouds)."""
    cost = torch.cdist(pred, target, p=2) ** 2
    a = torch.full((pred.shape[0],), 1.0 / pred.shape[0], device=pred.device)
    b = torch.full((target.shape[0],), 1.0 / target.shape[0], device=target.device)

    K = torch.exp(-cost / epsilon)
    u = torch.ones_like(a)
    for _ in range(50):
        v = b / (K.T @ u + 1e-8)
        u = a / (K @ v + 1e-8)
    transport_plan = u[:, None] * K * v[None, :]
    return (transport_plan * cost).sum()


def train_neural_sde(
    initial_states: np.ndarray,
    target_states: np.ndarray,
    config: NeuralSDEConfig,
    t_span: tuple[float, float] = (0.0, 1.0),
) -> CellDynamicsSDE:
    """Fit a CellDynamicsSDE so trajectories starting at initial_states
    land on a distribution matching target_states at t_span[1]."""
    device = torch.device("cuda" if config.device == "gpu" and torch.cuda.is_available() else "cpu")

    x0 = torch.tensor(initial_states, dtype=torch.float32, device=device)
    target = torch.tensor(target_states, dtype=torch.float32, device=device)

    sde = CellDynamicsSDE(state_dim=x0.shape[1], config=config).to(device)
    optimizer = torch.optim.Adam(sde.parameters(), lr=config.learning_rate)

    ts = torch.linspace(t_span[0], t_span[1], steps=20, device=device)
    n_samples = x0.shape[0]

    for epoch in range(config.n_epochs):
        perm = torch.randperm(n_samples, device=device)
        epoch_loss = 0.0

        for start in range(0, n_samples, config.batch_size):
            batch_idx = perm[start:start + config.batch_size]
            batch_x0 = x0[batch_idx]

            # sdeint_adjoint: memory-efficient backprop through the solver,
            # independent of the number of integration steps.
            trajectory = torchsde.sdeint_adjoint(
                sde, batch_x0, ts, method=config.solver,
            )
            simulated_final = trajectory[-1]

            target_batch_idx = torch.randperm(target.shape[0], device=device)[:batch_x0.shape[0]]
            loss = _sinkhorn_loss(simulated_final, target[target_batch_idx])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        if epoch % 20 == 0:
            print(f"epoch {epoch:4d}  loss {epoch_loss:.4f}")

    return sde

def train_neural_sde_multistage(
    segments: list[tuple[float, float, np.ndarray, np.ndarray]],
    config: NeuralSDEConfig,
) -> CellDynamicsSDE:
    """Fit a single CellDynamicsSDE across many consecutive timepoint pairs.

    segments: list of (t_start, t_end, source_states, target_states),
    one entry per consecutive pair of real timepoints (e.g. day 0->0.5,
    day 0.5->1.0, ...). t_start/t_end should be normalized to a shared
    scale (e.g. [0, 1] across the full time-course) for numerical
    stability - see Pipeline._split_by_consecutive_timepoints.

    The same drift/diffusion network is trained across all segments
    jointly, so it learns one continuous dynamical system rather than a
    separate model per pair.
    """
    device = torch.device("cuda" if config.device == "gpu" and torch.cuda.is_available() else "cpu")

    state_dim = segments[0][2].shape[1]
    sde = CellDynamicsSDE(state_dim=state_dim, config=config).to(device)
    optimizer = torch.optim.Adam(sde.parameters(), lr=config.learning_rate)

    for epoch in range(config.n_epochs):
        epoch_loss = 0.0

        for t_start, t_end, source_states, target_states in segments:
            x0 = torch.tensor(source_states, dtype=torch.float32, device=device)
            target = torch.tensor(target_states, dtype=torch.float32, device=device)

            n_samples = x0.shape[0]
            batch_idx = torch.randperm(n_samples, device=device)[:config.batch_size]
            batch_x0 = x0[batch_idx]

            ts = torch.linspace(t_start, t_end, steps=10, device=device)
            trajectory = torchsde.sdeint_adjoint(sde, batch_x0, ts, method=config.solver)
            simulated_final = trajectory[-1]

            target_idx = torch.randperm(target.shape[0], device=device)[:batch_x0.shape[0]]
            loss = _sinkhorn_loss(simulated_final, target[target_idx])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        if epoch % 20 == 0:
            print(f"epoch {epoch:4d}  loss {epoch_loss:.4f}  segments {len(segments)}")

    return sde
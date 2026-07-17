"""
Visualization for each pipeline stage's output.

These are plotting functions only - no computation happens here that
belongs upstream. Kept separate from evaluation/metrics.py: metrics
returns numbers for validation, this module returns figures for humans.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.figure import Figure


def plot_embedding(
    embedding: np.ndarray,
    labels: np.ndarray | None = None,
    title: str = "Diffusion map embedding",
) -> Figure:
    """2D scatter of the first two embedding dimensions, colored by an
    optional label array (e.g. cell type or timepoint)."""
    fig, ax = plt.subplots(figsize=(6, 5))
    scatter = ax.scatter(
        embedding[:, 0], embedding[:, 1],
        c=labels if labels is not None else "steelblue",
        cmap="viridis", s=8, alpha=0.8,
    )
    if labels is not None:
        fig.colorbar(scatter, ax=ax, label="label")
    ax.set_xlabel("component 1")
    ax.set_ylabel("component 2")
    ax.set_title(title)
    return fig


def plot_diffusion_time_sweep(
    embedding_fn,
    data,
    diffusion_times: list[float] = [0.1, 1.0, 5.0, 20.0],
) -> Figure:
    """Show how varying the diffusion time parameter t changes the
    embedding - the empirical companion to the e^{-t*lambda_i} derivation
    in the diffusion-map notebook.

    embedding_fn must be a callable(data, diffusion_time) -> (n, d) array.
    """
    fig, axes = plt.subplots(1, len(diffusion_times), figsize=(4 * len(diffusion_times), 4))
    for ax, t in zip(axes, diffusion_times):
        emb = embedding_fn(data, t)
        ax.scatter(emb[:, 0], emb[:, 1], s=6, alpha=0.7, color="steelblue")
        ax.set_title(f"t = {t}")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Effect of diffusion time on the embedding")
    return fig


def plot_coupling_heatmap(transport_matrix: np.ndarray, title: str = "OT coupling matrix") -> Figure:
    """Heatmap of the transport plan between source and target cells -
    useful for visually checking the coupling isn't just diffuse/uniform
    (a sign epsilon is too large)."""
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(transport_matrix, aspect="auto", cmap="magma")
    fig.colorbar(im, ax=ax, label="transport mass")
    ax.set_xlabel("target cells")
    ax.set_ylabel("source cells")
    ax.set_title(title)
    return fig


def plot_landscape_2d(
    sde_model,
    embedding: np.ndarray,
    grid_size: int = 30,
    device: str = "cpu",
) -> Figure:
    """Static 'Waddington landscape' plot: overlays the real cell
    embedding with arrows showing the learned drift field f_theta(x, t=0)
    at each grid point - the direction cells are pulled toward."""
    import torch

    x_min, x_max = embedding[:, 0].min(), embedding[:, 0].max()
    y_min, y_max = embedding[:, 1].min(), embedding[:, 1].max()
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, grid_size),
        np.linspace(y_min, y_max, grid_size),
    )
    grid_points = np.stack([xx.ravel(), yy.ravel()], axis=1)

    with torch.no_grad():
        grid_tensor = torch.tensor(grid_points, dtype=torch.float32, device=device)
        t0 = torch.zeros(1, device=device)
        drift = sde_model.f(t0, grid_tensor).cpu().numpy()

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(embedding[:, 0], embedding[:, 1], s=6, alpha=0.4, color="gray", label="cells")
    ax.quiver(
        grid_points[:, 0], grid_points[:, 1],
        drift[:, 0], drift[:, 1],
        color="crimson", alpha=0.7, scale=None,
    )
    ax.set_title("Learned drift field (Waddington landscape)")
    ax.legend(loc="upper right")
    return fig


def animate_trajectories(
    sde_model,
    initial_states: np.ndarray,
    t_span: tuple[float, float] = (0.0, 1.0),
    n_steps: int = 50,
    n_trajectories: int = 30,
    device: str = "cpu",
) -> FuncAnimation:
    """The final deliverable plot: simulate n_trajectories starting cells
    forward through the learned SDE and animate them flowing across the
    embedding space over time."""
    import torch
    import torchsde

    idx = np.random.default_rng(0).choice(
        initial_states.shape[0], size=min(n_trajectories, initial_states.shape[0]), replace=False
    )
    x0 = torch.tensor(initial_states[idx], dtype=torch.float32, device=device)
    ts = torch.linspace(t_span[0], t_span[1], steps=n_steps, device=device)

    with torch.no_grad():
        trajectory = torchsde.sdeint(sde_model, x0, ts, method="euler").cpu().numpy()

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(initial_states[:, 0], initial_states[:, 1], s=6, alpha=0.2, color="gray")
    scatter = ax.scatter(trajectory[0, :, 0], trajectory[0, :, 1], s=25, color="crimson")
    ax.set_title("Simulated cell trajectories")

    def update(frame):
        scatter.set_offsets(trajectory[frame])
        return (scatter,)

    return FuncAnimation(fig, update, frames=n_steps, interval=100, blit=True)

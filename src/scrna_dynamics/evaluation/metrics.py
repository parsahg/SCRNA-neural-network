"""
Evaluation metrics for the pipeline's outputs.

Three levels of validation, matching the three math-heavy stages:
- embedding quality (did the diffusion map preserve structure?)
- OT coupling quality (does the pseudotime ordering match known biology?)
- SDE quality (do simulated trajectories land where real cells actually go?)
"""
import numpy as np
import torch
from scipy.stats import spearmanr
from scipy.spatial.distance import cdist

from scrna_dynamics.dynamics.neural_sde import CellDynamicsSDE


def trustworthiness(high_dim: np.ndarray, low_dim: np.ndarray, n_neighbors: int = 15) -> float:
    """Standard manifold-learning quality metric: penalizes points that are
    close in the low-dim embedding but were far apart in the original
    high-dim space (i.e. false neighbors introduced by the embedding).
    Returns a score in [0, 1], higher is better.
    """
    n = high_dim.shape[0]
    dist_high = cdist(high_dim, high_dim)
    dist_low = cdist(low_dim, low_dim)

    rank_high = np.argsort(np.argsort(dist_high, axis=1), axis=1)
    knn_low = np.argsort(dist_low, axis=1)[:, 1:n_neighbors + 1]

    penalty = 0.0
    for i in range(n):
        for j in knn_low[i]:
            r = rank_high[i, j]
            if r > n_neighbors:
                penalty += r - n_neighbors

    normalizer = n * n_neighbors * (2 * n - 3 * n_neighbors - 1) / 2
    return 1.0 - (2.0 / normalizer) * penalty if normalizer > 0 else 0.0


def pseudotime_correlation(predicted_pseudotime: np.ndarray, known_stage: np.ndarray) -> float:
    """Spearman correlation between OT-derived pseudotime ordering and a
    known ground-truth developmental stage/label (when available in the
    dataset). Returns correlation in [-1, 1]; near 1 means the recovered
    ordering matches known biology.
    """
    correlation, _ = spearmanr(predicted_pseudotime, known_stage)
    return correlation


def coupling_entropy(transport_matrix: np.ndarray) -> float:
    """Average entropy of each row of the OT coupling matrix - a proxy for
    how 'confident' vs. 'diffuse' the transport plan is. Very high entropy
    can indicate epsilon (regularization) is too large, blurring the
    coupling into near-uniform mass transport.
    """
    row_sums = transport_matrix.sum(axis=1, keepdims=True)
    probs = transport_matrix / (row_sums + 1e-12)
    entropy = -np.sum(probs * np.log(probs + 1e-12), axis=1)
    return float(entropy.mean())


@torch.no_grad()
def simulated_vs_real_distance(
    sde_model: CellDynamicsSDE,
    initial_states: np.ndarray,
    real_target_states: np.ndarray,
    t_span: tuple[float, float] = (0.0, 1.0),
    n_steps: int = 20,
    device: str = "cpu",
) -> float:
    """Simulate trajectories from the trained SDE and compare the final
    simulated distribution to the real target-timepoint population, via
    mean pairwise distance between the two point clouds (a simple,
    interpretable stand-in for a full Wasserstein evaluation).
    """
    import torchsde

    x0 = torch.tensor(initial_states, dtype=torch.float32, device=device)
    ts = torch.linspace(t_span[0], t_span[1], steps=n_steps, device=device)

    trajectory = torchsde.sdeint(sde_model, x0, ts, method="euler")
    simulated_final = trajectory[-1].cpu().numpy()

    return float(cdist(simulated_final, real_target_states).mean())
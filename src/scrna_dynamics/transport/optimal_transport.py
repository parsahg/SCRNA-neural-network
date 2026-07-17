"""
Phase 3 - Optimal transport pseudotime.

Couples two timepoint populations (e.g. cells at t0 vs t1, in diffusion-map
space) via entropic-regularized OT. Backend is config-driven:

- backend='pot'    : exact Sinkhorn via POT. Fine up to a few thousand
                      cells per timepoint - O(n*m) cost matrix in memory.
- backend='moscot'  : low-rank, GPU-accelerated Sinkhorn via moscot/ott-jax.
                      Required at real single-cell scale (tens/hundreds of
                      thousands of cells per timepoint).
"""
import numpy as np
import ot
from scipy.spatial.distance import cdist
from scrna_dynamics.transport.base import TransportStrategy
from scrna_dynamics.utils.config import OptimalTransportConfig
class OptimalTransportCoupling(TransportStrategy):
    def __init__(self, config: OptimalTransportConfig):
        self.config = config

    def couple(self, source: np.ndarray, target: np.ndarray) -> np.ndarray:
        if self.config.backend == "pot":
            return self._couple_pot(source, target)
        if self.config.backend == "moscot":
            return self._couple_moscot(source, target)
        raise ValueError(f"Unknown OT backend: {self.config.backend!r}")

    def _couple_pot(self, source: np.ndarray, target: np.ndarray) -> np.ndarray:

        cost = cdist(source, target, metric="sqeuclidean")
        a = np.full(source.shape[0], 1.0 / source.shape[0])
        b = np.full(target.shape[0], 1.0 / target.shape[0])

        return ot.sinkhorn(
            a, b, cost,
            reg=self.config.epsilon,
            numItermax=self.config.max_iterations,
            stopThr=self.config.convergence_tol,
        )

    def _couple_moscot(self, source: np.ndarray, target: np.ndarray) -> np.ndarray:
        from moscot.problems.generic import SinkhornProblem
        import anndata as ad

        source_adata = ad.AnnData(X=source)
        target_adata = ad.AnnData(X=target)
        source_adata.obs["batch"] = "source"
        target_adata.obs["batch"] = "target"
        combined = ad.concat([source_adata, target_adata])

        # moscot's joint_attr expects a key in .obsm, not .X directly -
        # store the embedding there explicitly under its own name.
        combined.obsm["X_embedding"] = combined.X

        problem = SinkhornProblem(combined)
        problem = problem.prepare(
            key="batch",
            joint_attr="X_embedding",
        )
        problem = problem.solve(
            epsilon=self.config.epsilon,
            rank=self.config.rank,
            max_iterations=self.config.max_iterations,
            device=self.config.device,
        )

        return problem.solutions[("source", "target")].transport_matrix
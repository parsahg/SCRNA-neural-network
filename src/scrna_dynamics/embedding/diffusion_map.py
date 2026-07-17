"""
Phase 2 - Diffusion map embedding.

Two modes, controlled by config.approximate:
- Exact (small-data): scanpy's neighbors + diffmap, full eigendecomposition.
- Approximate (big-data): pynndescent for k-NN (already scanpy's default
  backend) + a Nystrom-extended eigensolve, so the expensive eigendecomp
  only runs on a random landmark subset instead of the full cell set.
"""
import numpy as np
import scanpy as sc
import anndata as ad
from scipy.sparse.linalg import eigsh
from sklearn.metrics import pairwise_distances

from scrna_dynamics.embedding.base import EmbeddingStrategy
from scrna_dynamics.utils.config import DiffusionMapConfig


class DiffusionMapEmbedding(EmbeddingStrategy):
    def __init__(self, config: DiffusionMapConfig, random_seed: int = 42):
        self.config = config
        self.random_seed = random_seed

    def fit_transform(self, data: ad.AnnData) -> np.ndarray:
        if self.config.approximate:
            return self._fit_transform_nystrom(data)
        return self._fit_transform_exact(data)

    def _fit_transform_exact(self, data: ad.AnnData) -> np.ndarray:
        data = data.copy()
        sc.pp.neighbors(data, n_neighbors=self.config.n_neighbors, use_rep="X_pca")
        sc.tl.diffmap(data, n_comps=self.config.n_components)

        eigenvalues = data.uns["diffmap_evals"]
        decay = np.exp(-self.config.diffusion_time * eigenvalues)
        return data.obsm["X_diffmap"] * decay

    def _fit_transform_nystrom(self, data: ad.AnnData) -> np.ndarray:
        X = np.asarray(data.obsm["X_pca"])
        n_cells = X.shape[0]
        sample_size = min(self.config.nystrom_sample_size, n_cells)

        rng = np.random.default_rng(self.random_seed)
        landmark_idx = rng.choice(n_cells, size=sample_size, replace=False)
        landmarks = X[landmark_idx]

        # Gaussian kernel on the landmark subset -> small, exact eigendecomp
        sigma = np.median(pairwise_distances(landmarks))
        W_ll = np.exp(-pairwise_distances(landmarks) ** 2 / (2 * sigma ** 2))
        d_ll = W_ll.sum(axis=1)
        L_ll = W_ll / np.sqrt(np.outer(d_ll, d_ll))

        k = min(self.config.n_components + 1, sample_size - 1)
        eigenvalues, eigenvectors = eigsh(L_ll, k=k, which="LA")
        order = np.argsort(-eigenvalues)
        eigenvalues, eigenvectors = eigenvalues[order][1:], eigenvectors[:, order][:, 1:]

        # Extend eigenvectors to all cells via the Nystrom formula
        # Extend eigenvectors to all cells via the Nystrom formula,
        # processed in chunks so we never hold an (n_cells x sample_size)
        # dense matrix in memory at once - critical at 100k+ cells.
        chunk_size = 5000
        extended = np.zeros((n_cells, eigenvectors.shape[1]))

        for start in range(0, n_cells, chunk_size):
            end = min(start + chunk_size, n_cells)
            chunk = X[start:end]

            W_chunk = np.exp(-pairwise_distances(chunk, landmarks) ** 2 / (2 * sigma ** 2))
            d_chunk = W_chunk.sum(axis=1)
            L_chunk = W_chunk / np.sqrt(np.outer(d_chunk, d_ll))

            extended[start:end] = L_chunk @ eigenvectors / eigenvalues

        decay = np.exp(-self.config.diffusion_time * (1 - eigenvalues))
        return extended * decay
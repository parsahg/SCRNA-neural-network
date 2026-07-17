"""
Strategy pattern interface for embedding methods.

Any embedding technique (diffusion maps, UMAP, ...) implements this
interface so the pipeline can swap between them via config without any
change to orchestration code.
"""
from abc import ABC, abstractmethod
import numpy as np
import anndata as ad


class EmbeddingStrategy(ABC):
    @abstractmethod
    def fit_transform(self, data: ad.AnnData) -> np.ndarray:
        """Return an (n_cells, n_components) low-dimensional embedding."""
        raise NotImplementedError
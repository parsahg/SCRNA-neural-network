"""
Strategy pattern interface for optimal transport backends.

Any OT method (exact Sinkhorn via POT, low-rank GPU Sinkhorn via moscot,
unbalanced OT, ...) implements this interface so the pipeline can swap
backends via config without touching orchestration code.
"""
from abc import ABC, abstractmethod
import numpy as np


class TransportStrategy(ABC):
    @abstractmethod
    def couple(self, source: np.ndarray, target: np.ndarray) -> np.ndarray:
        """Return an (n_source, n_target) transport coupling matrix between
        two timepoint populations, in the same embedding space."""
        raise NotImplementedError
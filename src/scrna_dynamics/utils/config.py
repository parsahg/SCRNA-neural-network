"""
Typed configuration objects for every pipeline stage.

Design intent: no hyperparameter is ever hardcoded inside a stage
implementation. Every stage receives its config object at construction
time (dependency injection), and the whole set is loaded from a single
YAML file by `load_config`. Big-data-specific fields (backend, device,
approximate) live alongside the small-data defaults so switching scale
is a config edit, not a code change.
"""
from dataclasses import dataclass, field
import yaml


@dataclass
class PreprocessingConfig:
    n_top_genes: int = 2000
    n_pca_components: int = 50
    normalize_target_sum: float = 1e4


@dataclass
class DiffusionMapConfig:
    n_neighbors: int = 15
    n_components: int = 10
    diffusion_time: float = 1.0
    approximate: bool = False
    nystrom_sample_size: int = 5000


@dataclass
class OptimalTransportConfig:
    epsilon: float = 0.05
    max_iterations: int = 500
    convergence_tol: float = 1e-6
    backend: str = "pot"           # 'pot' (small-data exact) or 'moscot' (GPU low-rank)
    rank: int = 100                # only used when backend == 'moscot'
    device: str = "cpu"


@dataclass
class NeuralSDEConfig:
    hidden_dim: int = 64
    n_layers: int = 3
    learning_rate: float = 1e-3
    n_epochs: int = 200
    batch_size: int = 128
    solver: str = "euler"
    device: str = "cpu"


@dataclass
class ExperimentConfig:
    dataset_name: str = "paul15"
    random_seed: int = 42
    backed_mode: bool = False
    use_sparse: bool = True
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    diffusion_map: DiffusionMapConfig = field(default_factory=DiffusionMapConfig)
    optimal_transport: OptimalTransportConfig = field(default_factory=OptimalTransportConfig)
    neural_sde: NeuralSDEConfig = field(default_factory=NeuralSDEConfig)
    max_cells_per_timepoint: int | None = None
    max_total_cells: int | None = None


def load_config(path: str) -> ExperimentConfig:
    """Load an ExperimentConfig from a YAML file.

    Any section or field absent from the file falls back to its dataclass
    default. Raises FileNotFoundError if the path does not exist (a typo'd
    path should fail loudly, not silently return defaults).
    """
    with open(path, "r") as f:
        raw = yaml.safe_load(f) or {}

    return ExperimentConfig(
        dataset_name=raw.get("dataset_name", "paul15"),
        random_seed=raw.get("random_seed", 42),
        max_cells_per_timepoint=raw.get("max_cells_per_timepoint"),
        backed_mode=raw.get("backed_mode", False),
        max_total_cells=raw.get("max_total_cells"),
        use_sparse=raw.get("use_sparse", True),
        preprocessing=PreprocessingConfig(**raw.get("preprocessing", {})),
        diffusion_map=DiffusionMapConfig(**raw.get("diffusion_map", {})),
        optimal_transport=OptimalTransportConfig(**raw.get("optimal_transport", {})),
        neural_sde=NeuralSDEConfig(**raw.get("neural_sde", {})),
    )

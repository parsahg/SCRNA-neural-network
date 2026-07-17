"""
Tests for utils/config.py, written before the implementation exists.

Run with: pytest tests/test_config.py -v
(Will fail on import until src/scrna_dynamics/utils/config.py is written —
that failure is expected and is the starting point of the TDD cycle.)
"""
import pytest
from src.scrna_dynamics.utils.config import load_config, ExperimentConfig


def test_load_config_returns_experiment_config(tmp_path):
    """load_config must return an ExperimentConfig instance."""
    config_path = tmp_path / "test.yaml"
    config_path.write_text("dataset_name: paul15\nrandom_seed: 7\n")

    config = load_config(str(config_path))

    assert isinstance(config, ExperimentConfig)
    assert config.dataset_name == "paul15"
    assert config.random_seed == 7


def test_load_config_applies_defaults_for_missing_sections(tmp_path):
    """If a section (e.g. neural_sde) is absent from the YAML, its
    dataclass defaults must still populate — no KeyError, no None."""
    config_path = tmp_path / "minimal.yaml"
    config_path.write_text("dataset_name: pancreas\n")

    config = load_config(str(config_path))

    assert config.neural_sde.hidden_dim == 64
    assert config.diffusion_map.n_neighbors == 15


def test_load_config_reads_big_data_fields(tmp_path):
    """Big-data-specific fields (backend, device, approximate) must load
    correctly from YAML into their respective sub-configs."""
    config_path = tmp_path / "bigdata.yaml"
    config_path.write_text(
        "optimal_transport:\n"
        "  backend: moscot\n"
        "  device: gpu\n"
        "  rank: 100\n"
        "diffusion_map:\n"
        "  approximate: true\n"
        "  nystrom_sample_size: 5000\n"
    )

    config = load_config(str(config_path))

    assert config.optimal_transport.backend == "moscot"
    assert config.optimal_transport.device == "gpu"
    assert config.optimal_transport.rank == 100
    assert config.diffusion_map.approximate is True
    assert config.diffusion_map.nystrom_sample_size == 5000


def test_load_config_missing_file_raises():
    """A missing config path should raise, not silently return defaults —
    a typo'd path should be loud, not a silent fallback to defaults."""
    with pytest.raises(FileNotFoundError):
        load_config("configs/does_not_exist.yaml")

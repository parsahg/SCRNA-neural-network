"""Tests for transport/optimal_transport.py."""
import numpy as np
import pytest

from scrna_dynamics.transport.optimal_transport import OptimalTransportCoupling
from scrna_dynamics.utils.config import OptimalTransportConfig


def _make_two_populations(n_source=50, n_target=60, seed=0):
    rng = np.random.default_rng(seed)
    source = rng.normal(0, 1, size=(n_source, 2))
    target = rng.normal(3, 1, size=(n_target, 2))
    return source, target


def test_pot_coupling_shape():
    source, target = _make_two_populations()
    config = OptimalTransportConfig(backend="pot", epsilon=0.1)
    strategy = OptimalTransportCoupling(config)

    coupling = strategy.couple(source, target)
    assert coupling.shape == (50, 60)


def test_pot_coupling_row_sums_are_uniform_marginal():
    """Each row of the coupling should sum to ~1/n_source, since we use
    uniform marginals on both sides."""
    source, target = _make_two_populations(n_source=40, n_target=40)
    config = OptimalTransportConfig(backend="pot", epsilon=0.1)
    strategy = OptimalTransportCoupling(config)

    coupling = strategy.couple(source, target)
    row_sums = coupling.sum(axis=1)
    np.testing.assert_allclose(row_sums, np.full(40, 1.0 / 40), atol=1e-3)


def test_pot_coupling_mass_concentrates_near_matching_points():
    """A source point should transport most of its mass to nearby target
    points, not far ones - sanity check that the coupling is meaningful,
    not just uniform noise."""
    source = np.array([[0.0, 0.0]])
    target = np.array([[0.1, 0.1], [10.0, 10.0]])
    config = OptimalTransportConfig(backend="pot", epsilon=0.01)
    strategy = OptimalTransportCoupling(config)

    coupling = strategy.couple(source, target)
    assert coupling[0, 0] > coupling[0, 1]


def test_unknown_backend_raises():
    source, target = _make_two_populations()
    config = OptimalTransportConfig(backend="not_a_real_backend")
    strategy = OptimalTransportCoupling(config)

    with pytest.raises(ValueError):
        strategy.couple(source, target)
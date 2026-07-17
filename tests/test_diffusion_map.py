"""Tests for embedding/diffusion_map.py."""
import numpy as np
import anndata as ad

from scrna_dynamics.embedding.diffusion_map import DiffusionMapEmbedding
from scrna_dynamics.utils.config import DiffusionMapConfig


def _make_pca_adata(n_cells=300, n_dims=20, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_cells, n_dims)).astype(np.float32)
    adata = ad.AnnData(X=X)
    adata.obsm["X_pca"] = X
    return adata


def test_exact_embedding_shape():
    adata = _make_pca_adata(n_cells=200)
    config = DiffusionMapConfig(n_neighbors=15, n_components=8, approximate=False)
    strategy = DiffusionMapEmbedding(config)

    embedding = strategy.fit_transform(adata)
    assert embedding.shape[0] == 200
    assert embedding.shape[1] <= 8


def test_nystrom_embedding_shape():
    adata = _make_pca_adata(n_cells=500)
    config = DiffusionMapConfig(
        n_components=8, approximate=True, nystrom_sample_size=100
    )
    strategy = DiffusionMapEmbedding(config, random_seed=1)

    embedding = strategy.fit_transform(adata)
    assert embedding.shape[0] == 500
    assert embedding.shape[1] <= 8


def test_nystrom_handles_sample_size_larger_than_data():
    """nystrom_sample_size exceeding n_cells shouldn't crash - should clip
    to n_cells instead."""
    adata = _make_pca_adata(n_cells=50)
    config = DiffusionMapConfig(
        n_components=5, approximate=True, nystrom_sample_size=5000
    )
    strategy = DiffusionMapEmbedding(config)

    embedding = strategy.fit_transform(adata)
    assert embedding.shape[0] == 50


def test_diffusion_time_changes_embedding_scale():
    """Different diffusion_time values should produce different embeddings
    (the e^{-t*lambda} decay should actually have an effect)."""
    adata = _make_pca_adata(n_cells=150)

    config_low = DiffusionMapConfig(n_components=5, diffusion_time=0.1, approximate=False)
    config_high = DiffusionMapConfig(n_components=5, diffusion_time=10.0, approximate=False)

    embedding_low = DiffusionMapEmbedding(config_low).fit_transform(adata)
    embedding_high = DiffusionMapEmbedding(config_high).fit_transform(adata)

    assert not np.allclose(embedding_low, embedding_high)
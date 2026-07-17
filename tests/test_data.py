"""Tests for data/loader.py and data/preprocessing.py."""
import numpy as np
import pytest
import anndata as ad
import scipy.sparse as sp

from scrna_dynamics.data.loader import load_dataset
from scrna_dynamics.data.preprocessing import preprocess
from scrna_dynamics.utils.config import PreprocessingConfig


def _make_fake_adata(n_cells=200, n_genes=500, sparse=True):
    rng = np.random.default_rng(0)
    counts = rng.poisson(1.0, size=(n_cells, n_genes)).astype(np.float32)
    if sparse:
        counts = sp.csr_matrix(counts)
    return ad.AnnData(X=counts)


def test_load_dataset_unknown_name_raises():
    with pytest.raises(ValueError):
        load_dataset("not_a_real_dataset")


def test_load_dataset_backed_mode(tmp_path):
    adata = _make_fake_adata()
    file_path = tmp_path / "fake.h5ad"
    adata.write_h5ad(file_path)

    loaded = load_dataset(str(file_path), backed=True)
    assert loaded.isbacked


def test_preprocess_keeps_sparse_when_configured():
    adata = _make_fake_adata(sparse=True)
    config = PreprocessingConfig(n_top_genes=50, n_pca_components=10)
    result = preprocess(adata, config, use_sparse=True)
    assert sp.issparse(result.X)


def test_preprocess_pca_shape():
    adata = _make_fake_adata(n_cells=200, n_genes=500)
    config = PreprocessingConfig(n_top_genes=100, n_pca_components=15)
    result = preprocess(adata, config, use_sparse=True)
    assert result.obsm["X_pca"].shape == (200, 15)


def test_preprocess_gene_selection():
    adata = _make_fake_adata(n_cells=200, n_genes=500)
    config = PreprocessingConfig(n_top_genes=80, n_pca_components=10)
    result = preprocess(adata, config, use_sparse=True)
    assert result.n_vars == 80


def test_preprocess_deterministic():
    adata = _make_fake_adata(n_cells=150, n_genes=300)
    config = PreprocessingConfig(n_top_genes=60, n_pca_components=10)

    result_a = preprocess(adata.copy(), config, use_sparse=True, random_seed=1)
    result_b = preprocess(adata.copy(), config, use_sparse=True, random_seed=1)

    np.testing.assert_allclose(
        np.asarray(result_a.obsm["X_pca"]),
        np.asarray(result_b.obsm["X_pca"]),
    )
"""Tests for pipeline/pipeline.py - orchestration only, stages are
exercised individually in their own test files."""
import numpy as np
import pytest
import anndata as ad

from scrna_dynamics.pipeline.pipeline import Pipeline
from scrna_dynamics.utils.config import ExperimentConfig


def _make_fake_adata_with_timepoints(n_cells=100, n_dims=20, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_cells, n_dims)).astype(np.float32)
    adata = ad.AnnData(X=X)
    adata.obsm["X_pca"] = X
    adata.obs["timepoint"] = np.where(np.arange(n_cells) < n_cells // 2, "day0", "day5")
    return adata


def test_split_by_time_returns_correct_groups():
    config = ExperimentConfig()
    pipeline = Pipeline(config, time_key="timepoint")

    adata = _make_fake_adata_with_timepoints(n_cells=100)
    embedding = adata.obsm["X_pca"]

    source, target = pipeline._split_by_time(adata, embedding)

    assert source.shape[0] == 50
    assert target.shape[0] == 50


def test_split_by_time_missing_key_raises():
    config = ExperimentConfig()
    pipeline = Pipeline(config, time_key="not_a_real_column")

    adata = _make_fake_adata_with_timepoints(n_cells=20)
    embedding = adata.obsm["X_pca"]

    with pytest.raises(KeyError):
        pipeline._split_by_time(adata, embedding)
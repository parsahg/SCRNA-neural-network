"""
Phase 1 - Preprocessing.

Normalization, highly-variable-gene selection, and PCA. When use_sparse is
True, the matrix is kept sparse end-to-end: sc.pp.scale is skipped (it
densifies, since it can introduce negative values) and PCA runs with
zero_center=False, which scanpy supports directly on sparse input via
truncated SVD.
"""
import scanpy as sc
import anndata as ad

from scrna_dynamics.utils.config import PreprocessingConfig


def preprocess(
    data: ad.AnnData,
    config: PreprocessingConfig,
    use_sparse: bool = True,
    random_seed: int = 42,
) -> ad.AnnData:
    """Run normalize -> log1p -> HVG -> PCA.

    Returns a new AnnData with `.obsm["X_pca"]` populated. If `data` is
    backed, it is realized into memory here (this is the deliberate point
    where big-data mode ends and the low-dimensional pipeline begins).
    """
    if data.isbacked:
        data = data.to_memory()
    data = data.copy()

    sc.pp.normalize_total(data, target_sum=config.normalize_target_sum)
    sc.pp.log1p(data)
    sc.pp.highly_variable_genes(data, n_top_genes=config.n_top_genes)
    data = data[:, data.var.highly_variable].copy()

    if use_sparse:
        sc.tl.pca(
            data,
            n_comps=config.n_pca_components,
            zero_center=False,
            random_state=random_seed,
        )
    else:
        sc.pp.scale(data, max_value=10)
        sc.tl.pca(data, n_comps=config.n_pca_components, random_state=random_seed)

    return data
"""
Phase 1 - Data ingestion.

Wraps scanpy's built-in datasets and local .h5ad files behind one function
so the rest of the pipeline never has to know where data physically comes
from. `backed=True` memory-maps the file instead of loading it fully into
RAM - this is the big-data entry point; downstream code must call
`.to_memory()` explicitly (in preprocessing) rather than assume it's dense.
"""
import scanpy as sc
import anndata as ad
import cellrank as cr


def load_dataset(name_or_path: str, backed: bool = False) -> ad.AnnData:
    """Load a single-cell dataset by built-in name or local .h5ad path.

    Built-in names: 'paul15', 'pancreas'.
    Any other string is treated as a path to a local .h5ad file.
    backed=True memory-maps the file (only valid for local paths).
    """
    if name_or_path == "paul15":
        return sc.datasets.paul15()
    if name_or_path == "pancreas":
        return sc.datasets.pbmc3k()  # placeholder - swap for real pancreas loader
    if name_or_path == "schiebinger19":
        path = "data/raw/datasets/reprogramming_schiebinger.h5ad"
        return sc.read_h5ad(path, backed="r" if backed else None)

    if name_or_path.endswith(".h5ad"):
        return sc.read_h5ad(name_or_path, backed="r" if backed else None)

    raise ValueError(f"Unknown dataset name or path: {name_or_path!r}")
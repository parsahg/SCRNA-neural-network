"""
CLI entry point for the full pipeline.

Usage:
    python scripts/run_pipeline.py --config configs/default.yaml
    python scripts/run_pipeline.py --config configs/default.yaml --time-key day
"""
import argparse
import sys
from pathlib import Path
import torch
import numpy as np

# allow running as `python scripts/run_pipeline.py` without installing the package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from scrna_dynamics.utils.config import load_config
from scrna_dynamics.pipeline.pipeline import Pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the scRNA-seq neural dynamics pipeline.")
    parser.add_argument(
        "--config", type=str, default="configs/default.yaml",
        help="Path to a YAML experiment config.",
    )
    parser.add_argument(
        "--time-key", type=str, default="timepoint",
        help="adata.obs column used to split source/target cells for OT.",
    )
    parser.add_argument(
        "--output-dir", type=str, default="data/processed",
        help="Where to save the trained SDE model and embeddings.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    config = load_config(args.config)
    print(f"Loaded config: dataset={config.dataset_name}, "
          f"backed_mode={config.backed_mode}, "
          f"ot_backend={config.optimal_transport.backend}")

    pipeline = Pipeline(config, time_key=args.time_key)
    result = pipeline.run()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save the SDE model (state_dict is a dict of tensors)
    torch.save(result.sde_model.state_dict(), output_dir / "sde_model.pt")
    torch.save(torch.from_numpy(result.embedding), output_dir / "embedding.pt")
    torch.save(result.coupling, output_dir / "coupling.pt")

    # Save the actual segment splits (t_start, t_end, source, target per
    # consecutive day-pair) so downstream analysis never needs to rerun
    # preprocessing/embedding just to know which cells were paired.
    segments = pipeline._split_by_consecutive_timepoints(result.adata, result.embedding)
    torch.save(segments, output_dir / "segments.pt")

    print(f"Done. Outputs written to {output_dir}/")


if __name__ == "__main__":
    main()
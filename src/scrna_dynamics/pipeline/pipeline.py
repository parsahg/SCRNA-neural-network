"""
Phase 5 - Pipeline orchestration.

Wires data -> preprocessing -> embedding -> OT pseudotime -> neural SDE
into one entry point, entirely driven by ExperimentConfig. This is the
only file that knows about all the stages; every stage itself stays
ignorant of its neighbors (only base.py interfaces + config objects are
shared), which is what keeps each one independently swappable and testable.
"""
from dataclasses import dataclass
import numpy as np
import anndata as ad

from scrna_dynamics.data.loader import load_dataset
from scrna_dynamics.data.preprocessing import preprocess
from scrna_dynamics.embedding.diffusion_map import DiffusionMapEmbedding
from scrna_dynamics.transport.optimal_transport import OptimalTransportCoupling
from scrna_dynamics.dynamics.neural_sde import CellDynamicsSDE
from scrna_dynamics.dynamics.trainer import train_neural_sde , train_neural_sde_multistage
from scrna_dynamics.utils.config import ExperimentConfig


@dataclass
class PipelineResult:
    adata: ad.AnnData
    embedding: np.ndarray
    coupling: list[np.ndarray]   # one per consecutive timepoint pair
    sde_model: CellDynamicsSDE

class Pipeline:
    """Orchestrates the full data -> embedding -> OT -> neural SDE run.

    time_key: the .obs column used to split cells into source/target
    populations for OT coupling (e.g. a 'day' or 'timepoint' column).
    """

    def __init__(self, config: ExperimentConfig, time_key: str = "timepoint"):
        self.config = config
        self.time_key = time_key
        self.embedding_strategy = DiffusionMapEmbedding(
            config.diffusion_map, random_seed=config.random_seed
        )
        self.transport_strategy = OptimalTransportCoupling(config.optimal_transport)

    def run(self) -> PipelineResult:
        adata = self._load_and_preprocess()
        embedding = self.embedding_strategy.fit_transform(adata)
        adata.obsm["X_embedding"] = embedding

        segments = self._split_by_consecutive_timepoints(adata, embedding)
        couplings = [
            self.transport_strategy.couple(source, target)
            for _, _, source, target in segments
        ]

        sde_model = train_neural_sde_multistage(
            segments=segments,
            config=self.config.neural_sde,
        )

        return PipelineResult(
            adata=adata,
            embedding=embedding,
            coupling=couplings,
            sde_model=sde_model,
        )

    def _load_and_preprocess(self) -> ad.AnnData:
        raw = load_dataset(self.config.dataset_name, backed=self.config.backed_mode)

        if self.config.max_total_cells is not None and raw.n_obs > self.config.max_total_cells:
            raw = self._stratified_subsample(raw)

        return preprocess(
            raw,
            self.config.preprocessing,
            use_sparse=self.config.use_sparse,
            random_seed=self.config.random_seed,
        )

    def _stratified_subsample(self, adata: ad.AnnData) -> ad.AnnData:
        """Subsample cells while preserving the proportion of each
        timepoint - critical here, since dropping whole days would break
        the consecutive-timepoint OT coupling downstream. Realizes the
        data into memory (required regardless, to index/copy a subset).
        """
        if adata.isbacked:
            adata = adata.to_memory()

        rng = np.random.default_rng(self.config.random_seed)
        times = adata.obs[self.time_key]
        frac = self.config.max_total_cells / adata.n_obs

        keep_idx = []
        for day, group in adata.obs.groupby(times):
            n_keep = max(1, int(len(group) * frac))
            idx = rng.choice(group.index, size=min(n_keep, len(group)), replace=False)
            keep_idx.extend(idx)

        return adata[keep_idx].copy()

    def _split_by_time(self, adata: ad.AnnData, embedding: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Split cells into earliest and latest timepoint groups for OT
        coupling. Assumes adata.obs[time_key] is ordinal/sortable."""
        if self.time_key not in adata.obs.columns:
            raise KeyError(
                f"'{self.time_key}' not found in adata.obs - pass the correct "
                f"time_key to Pipeline(), or add pseudo-time bins upstream."
            )

        times = adata.obs[self.time_key]
        earliest, latest = times.min(), times.max()

        source_mask = (times == earliest).to_numpy()
        target_mask = (times == latest).to_numpy()

        return embedding[source_mask], embedding[target_mask]
    
    def _split_by_consecutive_timepoints(
            self, adata: ad.AnnData, embedding: np.ndarray
        ) -> list[tuple[float, float, np.ndarray, np.ndarray]]:
            """Split cells into consecutive timepoint pairs for OT coupling,
            e.g. (day0, day0.5), (day0.5, day1), ... Real day values are
            normalized to [0, 1] across the full time-course for numerical
            stability in the SDE solver.
            """
            if self.time_key not in adata.obs.columns:
                raise KeyError(
                    f"'{self.time_key}' not found in adata.obs - pass the correct "
                    f"time_key to Pipeline(), or add pseudo-time bins upstream."
                )

            times = adata.obs[self.time_key].to_numpy(dtype=float)
            unique_days = np.sort(np.unique(times))
            day_min, day_max = unique_days.min(), unique_days.max()

            segments = []
            for day_a, day_b in zip(unique_days[:-1], unique_days[1:]):
                source_mask = times == day_a
                target_mask = times == day_b

                t_start = (day_a - day_min) / (day_max - day_min)
                t_end = (day_b - day_min) / (day_max - day_min)
                source_idx = np.where(source_mask)[0]
                target_idx = np.where(target_mask)[0]

                if self.config.max_cells_per_timepoint is not None:
                    rng = np.random.default_rng(self.config.random_seed)
                    if len(source_idx) > self.config.max_cells_per_timepoint:
                        source_idx = rng.choice(source_idx, self.config.max_cells_per_timepoint, replace=False)
                    if len(target_idx) > self.config.max_cells_per_timepoint:
                        target_idx = rng.choice(target_idx, self.config.max_cells_per_timepoint, replace=False)

                segments.append((t_start, t_end, embedding[source_idx], embedding[target_idx]))

            return segments
"""Service facade for deterministic cross-cell flotation gradient reduction."""

from __future__ import annotations

from typing import Sequence

from fluorite_col.froth_reducer.contracts import (
    FinalizedReduction,
    PartialReduction,
    empty_partial_reduction,
)
from fluorite_col.froth_reducer.flotation_fold import (
    finalize_partial_reduction,
    merge_partial_reductions,
    reduce_aligned_batch,
)
from fluorite_col.reagent_align.contracts import AlignedBatch


class FrothReducerService:
    """Computes and merges deterministic partial reductions across cell shards."""

    def create_identity(self, shift_batch: str, version_id: str) -> PartialReduction:
        """Create an empty partial reduction identity element."""
        return empty_partial_reduction(shift_batch, version_id)

    def reduce_batch(
        self, batch: AlignedBatch, weights: tuple[float, ...]
    ) -> PartialReduction:
        """Compute exact fixed-scale partial sums for an aligned batch."""
        return reduce_aligned_batch(batch, weights)

    def merge_partials(
        self, partials: Sequence[PartialReduction]
    ) -> PartialReduction:
        """Combine multiple partial reductions regardless of shard count or order."""
        return merge_partial_reductions(partials)

    def finalize(self, partial: PartialReduction) -> FinalizedReduction:
        """Finalize exact sums into normalized residual gradients once."""
        return finalize_partial_reduction(partial)

    def reduce_many_and_finalize(
        self,
        batches: Sequence[AlignedBatch],
        weights: tuple[float, ...],
        shift_batch: str,
        version_id: str,
    ) -> FinalizedReduction:
        """Reduce multiple shards/microbatches and finalize with a single division."""
        if not batches:
            return self.finalize(self.create_identity(shift_batch, version_id))
        partials = [self.reduce_batch(batch, weights) for batch in batches]
        merged = self.merge_partials(partials)
        return self.finalize(merged)

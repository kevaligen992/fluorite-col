"""Service facade for ingesting, masking, and sharding flotation pulp streams."""

from __future__ import annotations

from typing import Sequence

from fluorite_col.pulp_sharding.cell_chunker import (
    build_cell_shards,
    build_microbatch_slices,
    is_slot_structurally_valid,
    make_padding_sample,
    split_by_shift_window,
)
from fluorite_col.pulp_sharding.contracts import (
    MicrobatchSlice,
    PulpSample,
    ShardingReport,
    ShiftWindowSpec,
)


class PulpShardingService:
    """Coordinates shift-window filtering, cell sharding, and microbatch slicing."""

    def ingest_shift_stream(
        self,
        samples: Sequence[PulpSample],
        window: ShiftWindowSpec,
    ) -> ShardingReport:
        """Filter samples by strict half-open window and partition by cell_no."""
        in_window, outside = split_by_shift_window(samples, window)
        shards = build_cell_shards(in_window, window.shift_batch)
        valid_total = sum(shard.valid_count for shard in shards)
        blocked_total = sum(shard.blocked_count for shard in shards)
        padding_total = sum(shard.padding_count for shard in shards)
        rejected_ids = tuple(sorted(s.sample_id for s in outside))
        return ShardingReport(
            shift_batch=window.shift_batch,
            shards=shards,
            accepted_count=len(in_window),
            valid_count=valid_total,
            out_of_window_count=len(outside),
            blocked_count=blocked_total,
            padding_count=padding_total,
            rejected_sample_ids=rejected_ids,
        )

    def slice_microbatches(
        self,
        samples: Sequence[PulpSample],
        window: ShiftWindowSpec,
        batch_size: int,
        pad_tail: bool = False,
        canonical_sort: bool = False,
    ) -> tuple[MicrobatchSlice, ...]:
        """Filter samples into the shift window and emit fixed-size microbatches."""
        in_window, _ = split_by_shift_window(samples, window)
        ordered = sorted(in_window, key=lambda s: s.canonical_key()) if canonical_sort else list(in_window)
        return build_microbatch_slices(
            samples=ordered,
            shift_batch=window.shift_batch,
            batch_size=batch_size,
            pad_tail=pad_tail,
            pad_ts_ms=window.window_start_ms,
        )

    def create_padding_slot(
        self, shift_batch: str, cell_no: str, seq_idx: int, ts_ms: int
    ) -> PulpSample:
        """Create an explicit padding sample for alignment tests or tail-padded batches."""
        return make_padding_sample(shift_batch, cell_no, seq_idx, ts_ms)

    def is_valid_slot(self, sample: PulpSample) -> bool:
        """Check structural validity of a single pulp sample slot."""
        return is_slot_structurally_valid(sample)

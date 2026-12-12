"""Core sharding, masking, and half-open shift windowing kernels."""

from __future__ import annotations

import math
from typing import Sequence

from fluorite_col.pulp_sharding.contracts import (
    CellShard,
    MicrobatchSlice,
    PulpSample,
    ShiftWindowSpec,
)

NUMERIC_FIELDS = (
    "collector_gpt",
    "pulp_ph",
    "air_lpm",
    "caf2_pct",
    "sio2_pct",
    "caco3_pct",
)


def is_slot_structurally_valid(sample: PulpSample) -> bool:
    """Return True only if slot is non-padding, unblocked, and finite."""
    if sample.is_padding or sample.tube_blocked:
        return False
    for field_name in NUMERIC_FIELDS:
        val = getattr(sample, field_name)
        if not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            return False
    return True


def make_padding_sample(shift_batch: str, cell_no: str, seq_idx: int, ts_ms: int) -> PulpSample:
    """Construct an explicit zero-contribution padding slot."""
    return PulpSample(
        sample_id=f"PAD-{cell_no}-{seq_idx:05d}",
        cell_no=cell_no,
        shift_batch=shift_batch,
        ts_ms=ts_ms,
        collector_gpt=0.0,
        pulp_ph=0.0,
        air_lpm=0.0,
        caf2_pct=0.0,
        sio2_pct=0.0,
        caco3_pct=0.0,
        is_padding=True,
        tube_blocked=False,
    )


def split_by_shift_window(
    samples: Sequence[PulpSample], window: ShiftWindowSpec
) -> tuple[list[PulpSample], list[PulpSample]]:
    """Separate samples strictly inside [window_start_ms, window_end_ms) from outside."""
    in_window: list[PulpSample] = []
    outside: list[PulpSample] = []
    for sample in samples:
        if sample.is_padding:
            in_window.append(sample)
            continue
        if sample.shift_batch != window.shift_batch or not window.contains(sample.ts_ms):
            outside.append(sample)
            continue
        in_window.append(sample)
    return in_window, outside


def build_cell_shards(
    samples: Sequence[PulpSample], shift_batch: str
) -> tuple[CellShard, ...]:
    """Group samples by flotation cell_no with canonical intra-cell ordering."""
    buckets: dict[str, list[PulpSample]] = {}
    for sample in samples:
        buckets.setdefault(sample.cell_no, []).append(sample)

    shards: list[CellShard] = []
    for cell_no in sorted(buckets.keys()):
        ordered = tuple(sorted(buckets[cell_no], key=lambda s: s.canonical_key()))
        mask = tuple(is_slot_structurally_valid(s) for s in ordered)
        blocked_count = sum(1 for s in ordered if s.tube_blocked and not s.is_padding)
        padding_count = sum(1 for s in ordered if s.is_padding)
        shards.append(
            CellShard(
                cell_no=cell_no,
                shift_batch=shift_batch,
                samples=ordered,
                valid_mask=mask,
                blocked_count=blocked_count,
                padding_count=padding_count,
            )
        )
    return tuple(shards)


def build_microbatch_slices(
    samples: Sequence[PulpSample],
    shift_batch: str,
    batch_size: int,
    pad_tail: bool = False,
    pad_ts_ms: int = 0,
) -> tuple[MicrobatchSlice, ...]:
    """Slice a sample stream into microbatches with optional masked tail padding."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if not samples:
        return ()

    slices: list[MicrobatchSlice] = []
    total = len(samples)
    slice_idx = 0
    for start in range(0, total, batch_size):
        chunk = list(samples[start : start + batch_size])
        padded_slots = 0
        if pad_tail and len(chunk) < batch_size:
            deficit = batch_size - len(chunk)
            ref_cell = chunk[-1].cell_no if chunk else "CELL-PAD"
            ref_ts = pad_ts_ms or (chunk[-1].ts_ms if chunk else 0)
            for idx in range(deficit):
                chunk.append(make_padding_sample(shift_batch, ref_cell, slice_idx * batch_size + idx, ref_ts))
            padded_slots = deficit
        mask = tuple(is_slot_structurally_valid(s) for s in chunk)
        slices.append(
            MicrobatchSlice(
                slice_index=slice_idx,
                shift_batch=shift_batch,
                samples=tuple(chunk),
                valid_mask=mask,
                padded_slots=padded_slots,
            )
        )
        slice_idx += 1
    return tuple(slices)

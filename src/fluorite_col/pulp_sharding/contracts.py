"""Contracts for pulp stream sharding, sampling tube masking, and shift windows."""

from __future__ import annotations

from dataclasses import dataclass


class WindowBoundaryError(ValueError):
    """Raised when a shift window specification is malformed."""


@dataclass(frozen=True)
class PulpSample:
    """Single fluorite flotation cell XRF and reagent telemetry reading."""

    sample_id: str
    cell_no: str
    shift_batch: str
    ts_ms: int
    collector_gpt: float
    pulp_ph: float
    air_lpm: float
    caf2_pct: float
    sio2_pct: float
    caco3_pct: float
    is_padding: bool = False
    tube_blocked: bool = False

    def canonical_key(self) -> tuple[str, str, int]:
        """Deterministic sort key used across multi-cell merges."""
        return (self.cell_no, self.sample_id, self.ts_ms)


@dataclass(frozen=True)
class ShiftWindowSpec:
    """Half-open shift time window [window_start_ms, window_end_ms)."""

    shift_batch: str
    window_start_ms: int
    window_end_ms: int

    def __post_init__(self) -> None:
        if self.window_end_ms <= self.window_start_ms:
            raise WindowBoundaryError(
                f"window_end_ms ({self.window_end_ms}) must exceed window_start_ms ({self.window_start_ms})"
            )

    def contains(self, ts_ms: int) -> bool:
        """Strictly evaluate half-open membership [start, end)."""
        return self.window_start_ms <= ts_ms < self.window_end_ms


@dataclass(frozen=True)
class CellShard:
    """Flotation cell shard containing ordered samples and validity mask."""

    cell_no: str
    shift_batch: str
    samples: tuple[PulpSample, ...]
    valid_mask: tuple[bool, ...]
    blocked_count: int
    padding_count: int

    @property
    def valid_count(self) -> int:
        return sum(1 for flag in self.valid_mask if flag)


@dataclass(frozen=True)
class MicrobatchSlice:
    """Fixed-size microbatch slice with explicit slot validity mask."""

    slice_index: int
    shift_batch: str
    samples: tuple[PulpSample, ...]
    valid_mask: tuple[bool, ...]
    padded_slots: int

    @property
    def valid_count(self) -> int:
        return sum(1 for flag in self.valid_mask if flag)


@dataclass(frozen=True)
class ShardingReport:
    """Summary of shift ingestion across all active flotation cells."""

    shift_batch: str
    shards: tuple[CellShard, ...]
    accepted_count: int
    valid_count: int
    out_of_window_count: int
    blocked_count: int
    padding_count: int
    rejected_sample_ids: tuple[str, ...]

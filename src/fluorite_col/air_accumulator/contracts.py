"""Data contracts for fluorite microbatch gradient accumulation and stepping."""

from __future__ import annotations

from dataclasses import dataclass

from fluorite_col.concentrate_db.contracts import ConcentrateCheckpoint
from fluorite_col.froth_reducer.contracts import FinalizedReduction, PartialReduction


class StaleVersionAccumulatorError(ValueError):
    """Raised when an accumulator receives a partial from an inactive or mismatched version."""


@dataclass(frozen=True)
class ClipOutcome:
    """Global L2 norm clipping diagnostics for a finalized microbatch gradient."""

    raw_norm: float
    clipped_norm: float
    scale_factor: float
    was_clipped: bool
    clipped_grad: tuple[float, ...]


@dataclass(frozen=True)
class AccumulatorBuffer:
    """In-flight microbatch partial reduction bound strictly to (shift_batch, version_id)."""

    shift_batch: str
    version_id: str
    partial: PartialReduction
    microbatch_count: int


@dataclass(frozen=True)
class StepCommitOutcome:
    """Outcome of committing an accumulated gradient step to the checkpoint ledger."""

    shift_batch: str
    version_id: str
    batch_key: str
    already_committed: bool
    checkpoint: ConcentrateCheckpoint
    reduction: FinalizedReduction
    clip_outcome: ClipOutcome
    learning_rate: float

"""Public facade for microbatch gradient accumulation, clipping, and stepping."""

from fluorite_col.air_accumulator.contracts import (
    AccumulatorBuffer,
    ClipOutcome,
    StaleVersionAccumulatorError,
    StepCommitOutcome,
)
from fluorite_col.air_accumulator.service import AirAccumulatorService

__all__ = [
    "AccumulatorBuffer",
    "AirAccumulatorService",
    "ClipOutcome",
    "StaleVersionAccumulatorError",
    "StepCommitOutcome",
]

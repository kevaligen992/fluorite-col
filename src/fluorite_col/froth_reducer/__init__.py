"""Public facade for deterministic cross-cell flotation gradient reduction."""

from fluorite_col.froth_reducer.contracts import (
    FIXED_SCALE,
    GRAD_DIM,
    FinalizedReduction,
    PartialReduction,
    ReductionVersionMismatchError,
    empty_partial_reduction,
)
from fluorite_col.froth_reducer.service import FrothReducerService

__all__ = [
    "FIXED_SCALE",
    "FinalizedReduction",
    "FrothReducerService",
    "GRAD_DIM",
    "PartialReduction",
    "ReductionVersionMismatchError",
    "empty_partial_reduction",
]

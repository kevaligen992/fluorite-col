"""Contracts for deterministic fixed-scale flotation gradient reduction."""

from __future__ import annotations

from dataclasses import dataclass

GRAD_DIM = 8
FIXED_SCALE = 10**12
ZERO_SCALED_GRAD: tuple[int, ...] = tuple(0 for _ in range(GRAD_DIM))
ZERO_FLOAT_GRAD: tuple[float, ...] = tuple(0.0 for _ in range(GRAD_DIM))


class ReductionVersionMismatchError(ValueError):
    """Raised when attempting to merge reductions from different versions or shifts."""


@dataclass(frozen=True)
class PartialReduction:
    """Associative, commutative exact fixed-scale partial sum across cell shards."""

    shift_batch: str
    version_id: str
    scaled_grad_sums: tuple[int, ...]
    scaled_loss_sum: int
    scaled_sio2_err_sum: int
    scaled_caco3_err_sum: int
    scaled_weight_sum: int
    valid_count: int
    masked_count: int
    key_accumulator: int


@dataclass(frozen=True)
class FinalizedReduction:
    """Normalized gradient and residual metrics finalized once from merged partials."""

    shift_batch: str
    version_id: str
    mean_grad: tuple[float, ...]
    mean_loss: float
    mean_sio2_residual: float
    mean_caco3_residual: float
    effective_weight: float
    valid_count: int
    masked_count: int
    reduction_digest: str


def empty_partial_reduction(shift_batch: str, version_id: str) -> PartialReduction:
    """Create the additive identity partial reduction for a shift and rule version."""
    return PartialReduction(
        shift_batch=shift_batch,
        version_id=version_id,
        scaled_grad_sums=ZERO_SCALED_GRAD,
        scaled_loss_sum=0,
        scaled_sio2_err_sum=0,
        scaled_caco3_err_sum=0,
        scaled_weight_sum=0,
        valid_count=0,
        masked_count=0,
        key_accumulator=0,
    )

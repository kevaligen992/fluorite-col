"""Numerically stable L2 norm clipping and ore-grade decay stepping kernels."""

from __future__ import annotations

import math

from fluorite_col.air_accumulator.contracts import ClipOutcome

MIN_LEARNING_RATE = 1e-6


def compute_grade_decay_lr(
    lr_init: float,
    decay_rate: float,
    step_count: int,
    min_lr: float = MIN_LEARNING_RATE,
) -> float:
    """Compute monotonically decaying step size for flotation grade convergence."""
    if lr_init <= 0.0:
        raise ValueError("lr_init must be positive")
    if decay_rate < 0.0:
        raise ValueError("decay_rate must be non-negative")
    if step_count < 0:
        raise ValueError("step_count must be non-negative")
    decayed = lr_init / (1.0 + decay_rate * float(step_count))
    return decayed if decayed >= min_lr else min_lr


def clip_gradient_l2(grad: tuple[float, ...], clip_norm: float) -> ClipOutcome:
    """Clip gradient vector by global L2 norm using overflow-safe math.hypot."""
    if clip_norm <= 0.0:
        raise ValueError("clip_norm must be positive")
    for val in grad:
        if not math.isfinite(val):
            raise ValueError("Non-finite gradient encountered before clipping")

    raw_norm = math.hypot(*grad)
    if raw_norm <= clip_norm or raw_norm == 0.0:
        return ClipOutcome(
            raw_norm=raw_norm,
            clipped_norm=raw_norm,
            scale_factor=1.0,
            was_clipped=False,
            clipped_grad=grad,
        )

    scale = clip_norm / raw_norm
    clipped = tuple(val * scale for val in grad)
    clipped_norm = math.hypot(*clipped)
    return ClipOutcome(
        raw_norm=raw_norm,
        clipped_norm=clipped_norm,
        scale_factor=scale,
        was_clipped=True,
        clipped_grad=clipped,
    )


def apply_gradient_step(
    weights: tuple[float, ...],
    clipped_grad: tuple[float, ...],
    learning_rate: float,
) -> tuple[float, ...]:
    """Update 8-dimensional silica/calcite residual weights by one step."""
    if len(weights) != len(clipped_grad):
        raise ValueError("weights and clipped_grad dimensions must match")
    updated = tuple(w - learning_rate * g for w, g in zip(weights, clipped_grad))
    for val in updated:
        if not math.isfinite(val):
            raise ValueError("Weight update produced non-finite value")
    return updated

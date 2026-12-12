"""Fixed-scale canonical integer folding kernel for cross-cell flotation shards."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN
import hashlib
from typing import Sequence

from fluorite_col.froth_reducer.contracts import (
    FIXED_SCALE,
    FinalizedReduction,
    GRAD_DIM,
    PartialReduction,
    ReductionVersionMismatchError,
    ZERO_FLOAT_GRAD,
    empty_partial_reduction,
)
from fluorite_col.reagent_align.contracts import AlignedBatch, AlignedPulpRow

_SCALE_DEC = Decimal(FIXED_SCALE)
_MOD_256 = 1 << 256


def quantize_to_fixed(value: float) -> int:
    """Quantize a finite IEEE-754 float onto the exact 10^12 integer lattice."""
    scaled = Decimal.from_float(float(value)) * _SCALE_DEC
    return int(scaled.to_integral_value(rounding=ROUND_HALF_EVEN))


def _canonical_key_hash(row: AlignedPulpRow) -> int:
    key_text = f"{row.cell_no}|{row.sample_id}|{row.ts_ms}".encode("utf-8")
    return int(hashlib.sha256(key_text).hexdigest(), 16)


def _sample_residual_grad(
    row: AlignedPulpRow, weights: tuple[float, ...]
) -> tuple[tuple[float, ...], float, float, float]:
    """Compute 8-dim silica/calcite residual gradient and squared loss for one row."""
    x0, x1, x2, x3 = row.features
    pred_sio2 = (
        weights[0] * x0 + weights[1] * x1 + weights[2] * x2 + weights[3] * x3
    )
    pred_caco3 = (
        weights[4] * x0 + weights[5] * x1 + weights[6] * x2 + weights[7] * x3
    )
    err_sio2 = pred_sio2 - row.target_sio2
    err_caco3 = pred_caco3 - row.target_caco3
    w = row.row_weight
    grad = (
        w * err_sio2 * x0,
        w * err_sio2 * x1,
        w * err_sio2 * x2,
        w * err_sio2 * x3,
        w * err_caco3 * x0,
        w * err_caco3 * x1,
        w * err_caco3 * x2,
        w * err_caco3 * x3,
    )
    loss = 0.5 * w * (err_sio2 * err_sio2 + err_caco3 * err_caco3)
    return grad, loss, w * abs(err_sio2), w * abs(err_caco3)


def reduce_aligned_batch(
    batch: AlignedBatch, weights: tuple[float, ...]
) -> PartialReduction:
    """Fold an aligned batch in canonical sample-key order into fixed-scale integers."""
    if len(weights) != GRAD_DIM:
        raise ValueError(f"Expected {GRAD_DIM} weights, got {len(weights)}")

    grad_acc = [0] * GRAD_DIM
    loss_acc = 0
    sio2_acc = 0
    caco3_acc = 0
    weight_acc = 0
    valid_count = 0
    masked_count = 0
    key_acc = 0

    ordered_rows = sorted(batch.rows, key=lambda r: r.canonical_key())
    for row in ordered_rows:
        if not row.is_valid or row.row_weight <= 0.0:
            masked_count += 1
            continue
        grad, loss, abs_sio2, abs_caco3 = _sample_residual_grad(row, weights)
        for idx in range(GRAD_DIM):
            grad_acc[idx] += quantize_to_fixed(grad[idx])
        loss_acc += quantize_to_fixed(loss)
        sio2_acc += quantize_to_fixed(abs_sio2)
        caco3_acc += quantize_to_fixed(abs_caco3)
        weight_acc += quantize_to_fixed(row.row_weight)
        valid_count += 1
        key_acc = (key_acc + _canonical_key_hash(row)) % _MOD_256

    return PartialReduction(
        shift_batch=batch.shift_batch,
        version_id=batch.version_id,
        scaled_grad_sums=tuple(grad_acc),
        scaled_loss_sum=loss_acc,
        scaled_sio2_err_sum=sio2_acc,
        scaled_caco3_err_sum=caco3_acc,
        scaled_weight_sum=weight_acc,
        valid_count=valid_count,
        masked_count=masked_count,
        key_accumulator=key_acc,
    )


def merge_partial_reductions(
    partials: Sequence[PartialReduction],
) -> PartialReduction:
    """Associatively and commutatively combine partial reductions from arbitrary shards."""
    if not partials:
        raise ValueError("Cannot merge empty sequence of partial reductions")

    head = partials[0]
    grad_acc = list(head.scaled_grad_sums)
    loss_acc = head.scaled_loss_sum
    sio2_acc = head.scaled_sio2_err_sum
    caco3_acc = head.scaled_caco3_err_sum
    weight_acc = head.scaled_weight_sum
    valid_count = head.valid_count
    masked_count = head.masked_count
    key_acc = head.key_accumulator

    for part in partials[1:]:
        if part.shift_batch != head.shift_batch or part.version_id != head.version_id:
            raise ReductionVersionMismatchError(
                f"Cannot merge ({part.shift_batch}, {part.version_id}) into ({head.shift_batch}, {head.version_id})"
            )
        for idx in range(GRAD_DIM):
            grad_acc[idx] += part.scaled_grad_sums[idx]
        loss_acc += part.scaled_loss_sum
        sio2_acc += part.scaled_sio2_err_sum
        caco3_acc += part.scaled_caco3_err_sum
        weight_acc += part.scaled_weight_sum
        valid_count += part.valid_count
        masked_count += part.masked_count
        key_acc = (key_acc + part.key_accumulator) % _MOD_256

    return PartialReduction(
        shift_batch=head.shift_batch,
        version_id=head.version_id,
        scaled_grad_sums=tuple(grad_acc),
        scaled_loss_sum=loss_acc,
        scaled_sio2_err_sum=sio2_acc,
        scaled_caco3_err_sum=caco3_acc,
        scaled_weight_sum=weight_acc,
        valid_count=valid_count,
        masked_count=masked_count,
        key_accumulator=key_acc,
    )


def finalize_partial_reduction(partial: PartialReduction) -> FinalizedReduction:
    """Divide exact fixed-scale totals once by total effective weight."""
    digest_payload = (
        f"{partial.shift_batch}|{partial.version_id}|{partial.valid_count}|"
        f"{partial.scaled_weight_sum}|{partial.scaled_grad_sums}|"
        f"{partial.scaled_loss_sum}|{partial.key_accumulator:064x}"
    ).encode("utf-8")
    digest = hashlib.sha256(digest_payload).hexdigest()

    if partial.valid_count == 0 or partial.scaled_weight_sum <= 0:
        return FinalizedReduction(
            shift_batch=partial.shift_batch,
            version_id=partial.version_id,
            mean_grad=ZERO_FLOAT_GRAD,
            mean_loss=0.0,
            mean_sio2_residual=0.0,
            mean_caco3_residual=0.0,
            effective_weight=0.0,
            valid_count=0,
            masked_count=partial.masked_count,
            reduction_digest=digest,
        )

    denom = Decimal(partial.scaled_weight_sum)
    mean_grad = tuple(float(Decimal(val) / denom) for val in partial.scaled_grad_sums)
    mean_loss = float(Decimal(partial.scaled_loss_sum) / denom)
    mean_sio2 = float(Decimal(partial.scaled_sio2_err_sum) / denom)
    mean_caco3 = float(Decimal(partial.scaled_caco3_err_sum) / denom)
    eff_weight = float(denom / _SCALE_DEC)

    return FinalizedReduction(
        shift_batch=partial.shift_batch,
        version_id=partial.version_id,
        mean_grad=mean_grad,
        mean_loss=mean_loss,
        mean_sio2_residual=mean_sio2,
        mean_caco3_residual=mean_caco3,
        effective_weight=eff_weight,
        valid_count=partial.valid_count,
        masked_count=partial.masked_count,
        reduction_digest=digest,
    )


def ensure_identity(shift_batch: str, version_id: str) -> PartialReduction:
    return empty_partial_reduction(shift_batch, version_id)

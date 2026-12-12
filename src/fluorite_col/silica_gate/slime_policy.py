"""Slime anomaly scoring and inter-batch silica/calcite drift evaluation kernels."""

from __future__ import annotations

import math
import statistics
from typing import Mapping

from fluorite_col.froth_reducer.contracts import FinalizedReduction
from fluorite_col.silica_gate.contracts import (
    BatchDriftDecision,
    CellSlimeScore,
    DriftPolicyConfig,
)


def score_flotation_cells_for_slime(
    cell_residuals: Mapping[str, tuple[float, float]],
    policy: DriftPolicyConfig,
) -> tuple[CellSlimeScore, ...]:
    """Identify muddied/sliming flotation cells using robust median baseline deviation."""
    if not cell_residuals:
        return ()

    combined = {
        cell_no: math.hypot(sio2, caco3)
        for cell_no, (sio2, caco3) in cell_residuals.items()
    }
    baseline = statistics.median(combined.values()) if len(combined) >= 2 else 0.0
    severe_limit = policy.slime_cell_threshold * policy.severe_slime_multiplier

    decisions: list[CellSlimeScore] = []
    for cell_no in sorted(cell_residuals.keys()):
        sio2, caco3 = cell_residuals[cell_no]
        magnitude = combined[cell_no]
        excess = max(0.0, magnitude - baseline) if len(combined) >= 2 else magnitude
        if excess >= severe_limit:
            weight_factor = policy.quarantine_factor
            action = "quarantine"
        elif excess >= policy.slime_cell_threshold:
            weight_factor = policy.downweight_factor
            action = "downweight"
        else:
            weight_factor = 1.0
            action = "accept"
        decisions.append(
            CellSlimeScore(
                cell_no=cell_no,
                residual_sio2=sio2,
                residual_caco3=caco3,
                drift_score=excess,
                weight_factor=weight_factor,
                action=action,
            )
        )
    return tuple(decisions)


def judge_batch_drift(
    reduction: FinalizedReduction,
    previous_sio2: float,
    previous_caco3: float,
    policy: DriftPolicyConfig,
    has_prior_step: bool,
) -> BatchDriftDecision:
    """Evaluate inter-batch residual jump and gradient norm against policy bounds."""
    grad_l2 = math.hypot(*reduction.mean_grad)
    if has_prior_step:
        sio2_drift = abs(reduction.mean_sio2_residual - previous_sio2)
        caco3_drift = abs(reduction.mean_caco3_residual - previous_caco3)
    else:
        sio2_drift = 0.0
        caco3_drift = 0.0

    breaches: list[str] = []
    if sio2_drift > policy.max_sio2_drift:
        breaches.append(f"sio2_drift={sio2_drift:.3f}>{policy.max_sio2_drift:.3f}")
    if caco3_drift > policy.max_caco3_drift:
        breaches.append(f"caco3_drift={caco3_drift:.3f}>{policy.max_caco3_drift:.3f}")
    if grad_l2 > policy.max_grad_l2:
        breaches.append(f"grad_l2={grad_l2:.3f}>{policy.max_grad_l2:.3f}")

    passed = len(breaches) == 0
    reason = "within_bounds" if passed else ";".join(breaches)
    return BatchDriftDecision(
        shift_batch=reduction.shift_batch,
        version_id=reduction.version_id,
        sio2_drift=sio2_drift,
        caco3_drift=caco3_drift,
        grad_l2=grad_l2,
        passed=passed,
        reason=reason,
    )

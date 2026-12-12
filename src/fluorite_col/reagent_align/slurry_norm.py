"""Cancellation-safe slurry feature scaling, sentinel checks, and zero-var guards."""

from __future__ import annotations

import math
from typing import Sequence

from fluorite_col.concentrate_db.contracts import ReagentRuleVersion
from fluorite_col.pulp_sharding.contracts import PulpSample
from fluorite_col.reagent_align.contracts import (
    AlignedPulpRow,
    FEATURE_DIM,
    FeatureScaleStats,
    SentinelRuleSpec,
    ZERO_FEATURES,
)


def detect_sentinel_or_invalid(
    sample: PulpSample, spec: SentinelRuleSpec
) -> tuple[bool, bool]:
    """Return (is_valid, is_sentinel_isolated) for one pulp reading."""
    if sample.is_padding:
        return False, False
    if sample.tube_blocked:
        return False, True

    values = (
        sample.collector_gpt,
        sample.pulp_ph,
        sample.air_lpm,
        sample.caf2_pct,
        sample.sio2_pct,
        sample.caco3_pct,
    )
    for val in values:
        if not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            return False, True
        fval = float(val)
        if fval <= spec.sentinel_low or fval >= spec.sentinel_high:
            return False, True

    if not (spec.ph_min <= sample.pulp_ph <= spec.ph_max):
        return False, True
    if sample.collector_gpt < 0.0 or sample.air_lpm < 0.0:
        return False, True
    for pct in (sample.caf2_pct, sample.sio2_pct, sample.caco3_pct):
        if not (spec.pct_min <= pct <= spec.pct_max):
            return False, True
    return True, False


def extract_raw_features(sample: PulpSample) -> tuple[float, ...]:
    """Extract the 4 reagent & flotation column features."""
    return (
        float(sample.collector_gpt),
        float(sample.pulp_ph),
        float(sample.air_lpm),
        float(sample.caf2_pct),
    )


def build_rule_reference_stats(rule: ReagentRuleVersion) -> FeatureScaleStats:
    """Construct deterministic rule-anchored scaling statistics."""
    means = (rule.collector_base, rule.ph_target, rule.air_base, 95.0)
    stds = (50.0, 0.8, 8.0, 2.5)
    variances = tuple(s * s for s in stds)
    return FeatureScaleStats(
        version_id=rule.version_id,
        means=means,
        variances=variances,
        stds=stds,
        zero_var_mask=(False, False, False, False),
        valid_count=0,
        sentinel_count=0,
    )


def fit_shifted_scale_stats(
    samples: Sequence[PulpSample],
    rule: ReagentRuleVersion,
    spec: SentinelRuleSpec,
) -> FeatureScaleStats:
    """Compute shifted-anchor mean and variance immune to catastrophic cancellation."""
    valid_vecs: list[tuple[float, ...]] = []
    sentinel_count = 0
    for sample in samples:
        is_valid, is_sentinel = detect_sentinel_or_invalid(sample, spec)
        if is_sentinel:
            sentinel_count += 1
        if is_valid:
            valid_vecs.append(extract_raw_features(sample))

    count = len(valid_vecs)
    if count == 0:
        return FeatureScaleStats(
            version_id=rule.version_id,
            means=(rule.collector_base, rule.ph_target, rule.air_base, 95.0),
            variances=(0.0, 0.0, 0.0, 0.0),
            stds=(0.0, 0.0, 0.0, 0.0),
            zero_var_mask=(True, True, True, True),
            valid_count=0,
            sentinel_count=sentinel_count,
        )

    # Shift all observations by the first valid reading to preserve precision
    # when feature baselines are huge relative to per-sample spread.
    anchor = valid_vecs[0]
    means: list[float] = []
    variances: list[float] = []
    stds: list[float] = []
    zero_mask: list[bool] = []
    for dim in range(FEATURE_DIM):
        shifted = [vec[dim] - anchor[dim] for vec in valid_vecs]
        mean_shift = math.fsum(shifted) / count
        sq_devs = [(val - mean_shift) ** 2 for val in shifted]
        var = math.fsum(sq_devs) / count
        means.append(anchor[dim] + mean_shift)
        if var < spec.variance_floor:
            variances.append(0.0)
            stds.append(0.0)
            zero_mask.append(True)
        else:
            variances.append(var)
            stds.append(math.sqrt(var))
            zero_mask.append(False)

    return FeatureScaleStats(
        version_id=rule.version_id,
        means=tuple(means),
        variances=tuple(variances),
        stds=tuple(stds),
        zero_var_mask=tuple(zero_mask),
        valid_count=count,
        sentinel_count=sentinel_count,
    )


def scale_single_sample(
    sample: PulpSample,
    stats: FeatureScaleStats,
    spec: SentinelRuleSpec,
    cell_weight: float = 1.0,
) -> AlignedPulpRow:
    """Scale one sample with zero-var guard, clamping, and strict mask zeroing."""
    is_valid, is_sentinel = detect_sentinel_or_invalid(sample, spec)
    if not is_valid or cell_weight <= 0.0:
        return AlignedPulpRow(
            sample_id=sample.sample_id,
            cell_no=sample.cell_no,
            shift_batch=sample.shift_batch,
            ts_ms=sample.ts_ms,
            features=ZERO_FEATURES,
            target_sio2=0.0,
            target_caco3=0.0,
            is_valid=False,
            sentinel_isolated=is_sentinel,
            row_weight=0.0,
        )

    raw = extract_raw_features(sample)
    scaled: list[float] = []
    limit = spec.feature_clamp
    for dim in range(FEATURE_DIM):
        if stats.zero_var_mask[dim] or stats.stds[dim] <= 0.0:
            scaled.append(0.0)
        else:
            z = (raw[dim] - stats.means[dim]) / stats.stds[dim]
            if z > limit:
                z = limit
            elif z < -limit:
                z = -limit
            scaled.append(z)

    return AlignedPulpRow(
        sample_id=sample.sample_id,
        cell_no=sample.cell_no,
        shift_batch=sample.shift_batch,
        ts_ms=sample.ts_ms,
        features=tuple(scaled),
        target_sio2=float(sample.sio2_pct),
        target_caco3=float(sample.caco3_pct),
        is_valid=True,
        sentinel_isolated=False,
        row_weight=float(cell_weight),
    )

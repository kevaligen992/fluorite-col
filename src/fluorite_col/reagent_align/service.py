"""Service facade for slurry feature alignment and sentinel filtering."""

from __future__ import annotations

from typing import Mapping, Sequence

from fluorite_col.concentrate_db.contracts import ReagentRuleVersion
from fluorite_col.pulp_sharding.contracts import CellShard, MicrobatchSlice, PulpSample
from fluorite_col.reagent_align.contracts import (
    AlignedBatch,
    FeatureScaleStats,
    SentinelRuleSpec,
)
from fluorite_col.reagent_align.slurry_norm import (
    build_rule_reference_stats,
    fit_shifted_scale_stats,
    scale_single_sample,
)


class ReagentAlignService:
    """Applies shift-consistent feature scaling and densitometer sentinel isolation."""

    def __init__(self, spec: SentinelRuleSpec | None = None) -> None:
        self._spec = spec or SentinelRuleSpec()

    @property
    def spec(self) -> SentinelRuleSpec:
        return self._spec

    def reference_stats_for_rule(self, rule: ReagentRuleVersion) -> FeatureScaleStats:
        """Build deterministic rule-anchored scaling statistics."""
        return build_rule_reference_stats(rule)

    def fit_calibration_stats(
        self, samples: Sequence[PulpSample], rule: ReagentRuleVersion
    ) -> FeatureScaleStats:
        """Estimate cancellation-safe location/scale statistics from valid samples."""
        return fit_shifted_scale_stats(samples, rule, self._spec)

    def align_samples(
        self,
        samples: Sequence[PulpSample],
        shift_batch: str,
        rule: ReagentRuleVersion,
        stats: FeatureScaleStats | None = None,
        cell_weights: Mapping[str, float] | None = None,
    ) -> AlignedBatch:
        """Align a sample sequence using fixed reference stats so batching is invariant."""
        active_stats = stats or build_rule_reference_stats(rule)
        if active_stats.version_id != rule.version_id:
            raise ValueError(
                f"Scale stats version '{active_stats.version_id}' mismatches rule '{rule.version_id}'"
            )

        rows = []
        valid_count = 0
        masked_count = 0
        sentinel_count = 0
        weights_map = cell_weights or {}
        for sample in samples:
            weight = float(weights_map.get(sample.cell_no, 1.0))
            aligned = scale_single_sample(sample, active_stats, self._spec, cell_weight=weight)
            rows.append(aligned)
            if aligned.is_valid:
                valid_count += 1
            else:
                masked_count += 1
            if aligned.sentinel_isolated:
                sentinel_count += 1

        return AlignedBatch(
            shift_batch=shift_batch,
            version_id=rule.version_id,
            rows=tuple(rows),
            valid_count=valid_count,
            masked_count=masked_count,
            sentinel_count=sentinel_count,
            stats=active_stats,
        )

    def align_shard(
        self,
        shard: CellShard,
        rule: ReagentRuleVersion,
        stats: FeatureScaleStats | None = None,
        cell_weights: Mapping[str, float] | None = None,
    ) -> AlignedBatch:
        """Align one flotation cell shard."""
        return self.align_samples(
            samples=shard.samples,
            shift_batch=shard.shift_batch,
            rule=rule,
            stats=stats,
            cell_weights=cell_weights,
        )

    def align_microbatch(
        self,
        microbatch: MicrobatchSlice,
        rule: ReagentRuleVersion,
        stats: FeatureScaleStats | None = None,
        cell_weights: Mapping[str, float] | None = None,
    ) -> AlignedBatch:
        """Align one fixed-size microbatch slice."""
        return self.align_samples(
            samples=microbatch.samples,
            shift_batch=microbatch.shift_batch,
            rule=rule,
            stats=stats,
            cell_weights=cell_weights,
        )

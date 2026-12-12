"""Data contracts for pulp reagent feature alignment and sentinel isolation."""

from __future__ import annotations

from dataclasses import dataclass

FEATURE_DIM = 4
ZERO_FEATURES: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0)


@dataclass(frozen=True)
class SentinelRuleSpec:
    """Physical sensor bounds used to isolate blocked densitometer readings."""

    sentinel_low: float = -900.0
    sentinel_high: float = 9999.0
    ph_min: float = 0.0
    ph_max: float = 14.0
    pct_min: float = 0.0
    pct_max: float = 100.0
    feature_clamp: float = 8.0
    variance_floor: float = 1e-12


@dataclass(frozen=True)
class FeatureScaleStats:
    """Reference location and dispersion statistics for 4 flotation process features."""

    version_id: str
    means: tuple[float, ...]
    variances: tuple[float, ...]
    stds: tuple[float, ...]
    zero_var_mask: tuple[bool, ...]
    valid_count: int
    sentinel_count: int


@dataclass(frozen=True)
class AlignedPulpRow:
    """Normalized single-cell sample with strict mask and zero-contribution guarantee."""

    sample_id: str
    cell_no: str
    shift_batch: str
    ts_ms: int
    features: tuple[float, ...]
    target_sio2: float
    target_caco3: float
    is_valid: bool
    sentinel_isolated: bool
    row_weight: float

    def canonical_key(self) -> tuple[str, str, int]:
        return (self.cell_no, self.sample_id, self.ts_ms)


@dataclass(frozen=True)
class AlignedBatch:
    """Aligned batch of flotation pulp rows tied to a specific rule version."""

    shift_batch: str
    version_id: str
    rows: tuple[AlignedPulpRow, ...]
    valid_count: int
    masked_count: int
    sentinel_count: int
    stats: FeatureScaleStats

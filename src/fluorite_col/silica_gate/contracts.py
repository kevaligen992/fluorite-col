"""Data contracts for drift gating, slime cell quarantine, and assay retraction."""

from __future__ import annotations

from dataclasses import dataclass

from fluorite_col.concentrate_db.contracts import VersionRollbackRecord


@dataclass(frozen=True)
class DriftPolicyConfig:
    """Thresholds for inter-batch silica/calcite drift and cell sliming isolation."""

    max_sio2_drift: float = 3.5
    max_caco3_drift: float = 4.0
    max_grad_l2: float = 15.0
    slime_cell_threshold: float = 2.8
    severe_slime_multiplier: float = 2.0
    downweight_factor: float = 0.15
    quarantine_factor: float = 0.0


@dataclass(frozen=True)
class CellSlimeScore:
    """Per-cell sliming evaluation and resulting gradient weight multiplier."""

    cell_no: str
    residual_sio2: float
    residual_caco3: float
    drift_score: float
    weight_factor: float
    action: str


@dataclass(frozen=True)
class BatchDriftDecision:
    """Batch-level drift verdict across silica, calcite, and gradient norm."""

    shift_batch: str
    version_id: str
    sio2_drift: float
    caco3_drift: float
    grad_l2: float
    passed: bool
    reason: str


@dataclass(frozen=True)
class LateAssayRetractionResult:
    """Outcome of retracting a previously committed late or corrupted XRF batch."""

    batch_key: str
    shift_batch: str
    retracted: bool
    restored_step_count: int
    restored_revision: int
    restored_weights: tuple[float, ...]


@dataclass(frozen=True)
class GuardedRollbackResult:
    """Outcome of an atomic rule rollback paired with accumulator eviction."""

    rollback: VersionRollbackRecord
    evicted_buffers: tuple[str, ...]

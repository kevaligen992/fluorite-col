"""Data contracts and domain errors for the concentrate checkpoint store."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

WEIGHT_DIM = 8
ZERO_WEIGHTS: tuple[float, ...] = tuple(0.0 for _ in range(WEIGHT_DIM))


class ConcentrateStoreError(Exception):
    """Base error raised by the concentrate persistence layer."""


class RevisionConflictError(ConcentrateStoreError):
    """Raised when an optimistic checkpoint update sees a stale revision."""


class BatchDigestConflictError(ConcentrateStoreError):
    """Raised when an existing batch_key is replayed with a different digest."""


class VersionNotFoundError(ConcentrateStoreError):
    """Raised when a referenced reagent rule version does not exist."""


class InactiveVersionError(ConcentrateStoreError):
    """Raised when a batch targets a rolled-back or superseded rule version."""


@dataclass(frozen=True)
class ReagentRuleVersion:
    """Versioned flotation reagent control & optimization parameters."""

    version_id: str
    collector_base: float
    ph_target: float
    air_base: float
    clip_norm: float
    decay_rate: float
    lr_init: float
    status: str = "active"
    created_at: int = 0


@dataclass(frozen=True)
class ConcentrateCheckpoint:
    """Persisted silicon/calcite residual gradient weights for a shift batch."""

    shift_batch: str
    version_id: str
    revision: int
    step_count: int
    weights: tuple[float, ...]
    residual_sio2: float
    residual_caco3: float
    digest: str
    updated_at: int = 0


@dataclass(frozen=True)
class CommittedBatchRecord:
    """Idempotent record of a committed flotation microbatch."""

    batch_key: str
    shift_batch: str
    version_id: str
    sample_count: int
    digest: str
    pre_weights: tuple[float, ...]
    pre_step_count: int
    retracted: bool = False
    committed_at: int = 0


@dataclass(frozen=True)
class CommitBatchResult:
    """Result returned by idempotent batch registration."""

    already_committed: bool
    record: CommittedBatchRecord


@dataclass(frozen=True)
class QuarantinedCellRecord:
    """Record of an anomalous sliming flotation cell down-weighted or isolated."""

    quarantine_id: str
    shift_batch: str
    cell_no: str
    version_id: str
    drift_score: float
    reason: str
    weight_factor: float
    created_at: int = 0


@dataclass(frozen=True)
class VersionRollbackRecord:
    """Audit outcome of a reagent rule version rollback."""

    previous_version_id: str
    active_version_id: str
    invalidated_shifts: tuple[str, ...]
    reason: str


def compute_checkpoint_digest(
    shift_batch: str,
    version_id: str,
    step_count: int,
    weights: tuple[float, ...],
) -> str:
    """Compute a canonical SHA-256 fingerprint for a concentrate checkpoint."""
    payload = {
        "shift_batch": shift_batch,
        "version_id": version_id,
        "step_count": step_count,
        "weights": [f"{w:.12f}" for w in weights],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def default_rule_version(version_id: str = "rule-v1") -> ReagentRuleVersion:
    """Return baseline fluorite reverse-flotation reagent rule parameters."""
    return ReagentRuleVersion(
        version_id=version_id,
        collector_base=420.0,
        ph_target=9.2,
        air_base=36.0,
        clip_norm=2.5,
        decay_rate=0.05,
        lr_init=0.08,
        status="active",
        created_at=1,
    )

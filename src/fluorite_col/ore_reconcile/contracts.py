"""Data contracts for reconciliation audits, five-mode replays, and benchmarks."""

from __future__ import annotations

from dataclasses import dataclass

from fluorite_col.air_accumulator.contracts import StepCommitOutcome
from fluorite_col.pulp_sharding.contracts import ShardingReport
from fluorite_col.silica_gate.contracts import BatchDriftDecision, CellSlimeScore


@dataclass(frozen=True)
class PipelineBatchOutcome:
    """Combined result of processing one shift batch end-to-end."""

    shift_batch: str
    version_id: str
    batch_key: str
    sharding: ShardingReport
    cell_scores: tuple[CellSlimeScore, ...]
    drift_decision: BatchDriftDecision
    commit: StepCommitOutcome


@dataclass(frozen=True)
class ReconciliationReport:
    """Pre/post shift checkpoint reconciliation digest and operational counters."""

    shift_batch: str
    active_version_id: str
    pre_revision: int
    post_revision: int
    pre_step_count: int
    post_step_count: int
    committed_batch_count: int
    retracted_batch_count: int
    quarantined_cell_count: int
    residual_sio2: float
    residual_caco3: float
    checkpoint_digest: str
    reconcile_digest: str


@dataclass(frozen=True)
class FiveModeEquivalenceReport:
    """Result of cross-checking five execution modes on identical pulp readings."""

    passed: bool
    max_grad_delta: float
    max_weight_delta: float
    all_digests_equal: bool
    mode_digests: dict[str, str]
    valid_sample_count: int


@dataclass(frozen=True)
class VersionSwapReplayReport:
    """Result of replaying a mid-flight rule version rollback and dirty-batch rejection."""

    previous_version_id: str
    active_version_id: str
    evicted_buffers: tuple[str, ...]
    stale_batch_rejected: bool
    weights_unpolluted: bool


@dataclass(frozen=True)
class BenchmarkReport:
    """Throughput, latency, and memory scaling metrics for O(N) microbatch reduction."""

    items: int
    batch_size: int
    elapsed_ms: float
    items_per_sec: float
    p95_latency_ms: float
    peak_memory_kb: float
    double_n_time_ratio: float

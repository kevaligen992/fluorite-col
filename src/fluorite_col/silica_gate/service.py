"""Service facade for drift gating, cell quarantine, retraction, and rollback."""

from __future__ import annotations

from typing import Mapping

from fluorite_col.air_accumulator.service import AirAccumulatorService
from fluorite_col.concentrate_db.contracts import (
    ConcentrateCheckpoint,
    QuarantinedCellRecord,
)
from fluorite_col.concentrate_db.service import ConcentrateStoreService
from fluorite_col.froth_reducer.contracts import FinalizedReduction
from fluorite_col.silica_gate.contracts import (
    BatchDriftDecision,
    CellSlimeScore,
    DriftPolicyConfig,
    GuardedRollbackResult,
    LateAssayRetractionResult,
)
from fluorite_col.silica_gate.slime_policy import (
    judge_batch_drift,
    score_flotation_cells_for_slime,
)


class SilicaGateService:
    """Enforces flotation drift gates, mudded-cell down-weighting, and rollbacks."""

    def __init__(
        self,
        store: ConcentrateStoreService,
        accumulator: AirAccumulatorService,
        policy: DriftPolicyConfig | None = None,
    ) -> None:
        self._store = store
        self._accumulator = accumulator
        self._policy = policy or DriftPolicyConfig()

    @property
    def policy(self) -> DriftPolicyConfig:
        return self._policy

    def assess_and_quarantine_cells(
        self,
        shift_batch: str,
        version_id: str,
        cell_residuals: Mapping[str, tuple[float, float]],
    ) -> tuple[dict[str, float], tuple[CellSlimeScore, ...]]:
        """Score cells for sliming, persist quarantined/down-weighted cells, and return weights."""
        scores = score_flotation_cells_for_slime(cell_residuals, self._policy)
        cell_weights: dict[str, float] = {}
        for item in scores:
            cell_weights[item.cell_no] = item.weight_factor
            if item.action in ("downweight", "quarantine"):
                qid = f"Q-{shift_batch}-{version_id}-{item.cell_no}"
                self._store.record_quarantined_cell(
                    QuarantinedCellRecord(
                        quarantine_id=qid,
                        shift_batch=shift_batch,
                        cell_no=item.cell_no,
                        version_id=version_id,
                        drift_score=item.drift_score,
                        reason=f"cell_{item.action}_slime_excess",
                        weight_factor=item.weight_factor,
                    )
                )
        return cell_weights, scores

    def evaluate_batch_drift(
        self,
        reduction: FinalizedReduction,
        prior_checkpoint: ConcentrateCheckpoint | None,
    ) -> BatchDriftDecision:
        """Compare finalized reduction against previous checkpoint residuals."""
        has_prior = prior_checkpoint is not None and prior_checkpoint.step_count > 0
        prev_sio2 = prior_checkpoint.residual_sio2 if prior_checkpoint is not None else 0.0
        prev_caco3 = prior_checkpoint.residual_caco3 if prior_checkpoint is not None else 0.0
        return judge_batch_drift(
            reduction=reduction,
            previous_sio2=prev_sio2,
            previous_caco3=prev_caco3,
            policy=self._policy,
            has_prior_step=has_prior,
        )

    def retract_late_xrf_batch(self, batch_key: str) -> LateAssayRetractionResult:
        """Retract a late/corrupted committed batch and restore pre-batch checkpoint."""
        record = self._store.retract_committed_batch(batch_key)
        if record is None:
            return LateAssayRetractionResult(
                batch_key=batch_key,
                shift_batch="",
                retracted=False,
                restored_step_count=0,
                restored_revision=0,
                restored_weights=(),
            )

        self._accumulator.invalidate_shift(record.shift_batch)
        current_cp = self._store.get_or_init_checkpoint(record.shift_batch, record.version_id)
        restored = ConcentrateCheckpoint(
            shift_batch=record.shift_batch,
            version_id=record.version_id,
            revision=current_cp.revision,
            step_count=record.pre_step_count,
            weights=record.pre_weights,
            residual_sio2=0.0,
            residual_caco3=0.0,
            digest=current_cp.digest,
        )
        saved = self._store.save_checkpoint_optimistic(
            restored, expected_revision=current_cp.revision
        )
        return LateAssayRetractionResult(
            batch_key=batch_key,
            shift_batch=record.shift_batch,
            retracted=True,
            restored_step_count=saved.step_count,
            restored_revision=saved.revision,
            restored_weights=saved.weights,
        )

    def guarded_rollback_version(
        self, target_version_id: str, reason: str = "drift_guard_rollback"
    ) -> GuardedRollbackResult:
        """Rollback rule version and evict any in-flight accumulators from the old version."""
        rollback = self._store.rollback_rule_version(target_version_id, reason=reason)
        evicted = (
            self._accumulator.invalidate_version(rollback.previous_version_id)
            if rollback.previous_version_id
            else ()
        )
        return GuardedRollbackResult(rollback=rollback, evicted_buffers=evicted)

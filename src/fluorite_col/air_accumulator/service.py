"""Service facade for microbatch accumulation, clipping, and checkpoint stepping."""

from __future__ import annotations

from fluorite_col.air_accumulator.contracts import (
    AccumulatorBuffer,
    ClipOutcome,
    StaleVersionAccumulatorError,
    StepCommitOutcome,
)
from fluorite_col.air_accumulator.grade_stepper import (
    apply_gradient_step,
    clip_gradient_l2,
    compute_grade_decay_lr,
)
from fluorite_col.concentrate_db.contracts import (
    ConcentrateCheckpoint,
    InactiveVersionError,
)
from fluorite_col.concentrate_db.service import ConcentrateStoreService
from fluorite_col.froth_reducer.contracts import PartialReduction
from fluorite_col.froth_reducer.service import FrothReducerService


class AirAccumulatorService:
    """Stages microbatch partials and commits clipped steps with optimistic locking."""

    def __init__(
        self,
        store: ConcentrateStoreService,
        reducer: FrothReducerService,
    ) -> None:
        self._store = store
        self._reducer = reducer
        self._buffers: dict[str, AccumulatorBuffer] = {}

    def get_buffer(self, shift_batch: str) -> AccumulatorBuffer | None:
        """Inspect the current staged accumulator buffer for a shift batch."""
        return self._buffers.get(shift_batch)

    def invalidate_shift(self, shift_batch: str) -> bool:
        """Discard any staged microbatches for a shift batch."""
        return self._buffers.pop(shift_batch, None) is not None

    def invalidate_version(self, version_id: str) -> tuple[str, ...]:
        """Evict all staged buffers belonging to a rolled-back or superseded version."""
        evicted = [
            shift for shift, buf in self._buffers.items() if buf.version_id == version_id
        ]
        for shift in evicted:
            self._buffers.pop(shift, None)
        return tuple(sorted(evicted))

    def stage_partial(self, partial: PartialReduction) -> AccumulatorBuffer:
        """Merge a microbatch partial reduction into the shift accumulator buffer."""
        try:
            self._store.assert_active_version(partial.version_id)
        except InactiveVersionError as exc:
            raise StaleVersionAccumulatorError(str(exc)) from exc

        existing = self._buffers.get(partial.shift_batch)
        if existing is None:
            buf = AccumulatorBuffer(
                shift_batch=partial.shift_batch,
                version_id=partial.version_id,
                partial=partial,
                microbatch_count=1,
            )
            self._buffers[partial.shift_batch] = buf
            return buf

        if existing.version_id != partial.version_id:
            raise StaleVersionAccumulatorError(
                f"Buffer for '{partial.shift_batch}' is bound to '{existing.version_id}', "
                f"rejecting partial for '{partial.version_id}'"
            )

        merged = self._reducer.merge_partials((existing.partial, partial))
        buf = AccumulatorBuffer(
            shift_batch=partial.shift_batch,
            version_id=partial.version_id,
            partial=merged,
            microbatch_count=existing.microbatch_count + 1,
        )
        self._buffers[partial.shift_batch] = buf
        return buf

    def flush_and_commit(
        self,
        shift_batch: str,
        batch_key: str,
        expected_revision: int | None = None,
    ) -> StepCommitOutcome:
        """Finalize accumulated microbatches, clip gradient, and advance checkpoint."""
        buf = self._buffers.get(shift_batch)
        if buf is None:
            raise ValueError(f"No staged microbatches found for shift '{shift_batch}'")

        try:
            active_rule = self._store.assert_active_version(buf.version_id)
        except InactiveVersionError as exc:
            self._buffers.pop(shift_batch, None)
            raise StaleVersionAccumulatorError(str(exc)) from exc

        reduction = self._reducer.finalize(buf.partial)
        checkpoint = self._store.get_or_init_checkpoint(shift_batch, active_rule.version_id)
        commit_res = self._store.commit_batch_idempotent(
            batch_key=batch_key,
            shift_batch=shift_batch,
            version_id=active_rule.version_id,
            sample_count=reduction.valid_count,
            digest=reduction.reduction_digest,
            pre_weights=checkpoint.weights,
            pre_step_count=checkpoint.step_count,
        )
        if commit_res.already_committed:
            self._buffers.pop(shift_batch, None)
            noop_clip = ClipOutcome(0.0, 0.0, 1.0, False, reduction.mean_grad)
            lr = compute_grade_decay_lr(
                active_rule.lr_init, active_rule.decay_rate, checkpoint.step_count
            )
            return StepCommitOutcome(
                shift_batch=shift_batch,
                version_id=active_rule.version_id,
                batch_key=batch_key,
                already_committed=True,
                checkpoint=checkpoint,
                reduction=reduction,
                clip_outcome=noop_clip,
                learning_rate=lr,
            )

        clip_outcome = clip_gradient_l2(reduction.mean_grad, active_rule.clip_norm)
        lr = compute_grade_decay_lr(
            active_rule.lr_init, active_rule.decay_rate, checkpoint.step_count
        )
        if reduction.valid_count > 0:
            new_weights = apply_gradient_step(
                checkpoint.weights, clip_outcome.clipped_grad, lr
            )
            new_step = checkpoint.step_count + 1
        else:
            new_weights = checkpoint.weights
            new_step = checkpoint.step_count

        target_rev = checkpoint.revision if expected_revision is None else expected_revision
        next_cp = ConcentrateCheckpoint(
            shift_batch=shift_batch,
            version_id=active_rule.version_id,
            revision=target_rev,
            step_count=new_step,
            weights=new_weights,
            residual_sio2=reduction.mean_sio2_residual,
            residual_caco3=reduction.mean_caco3_residual,
            digest=checkpoint.digest,
        )
        saved = self._store.save_checkpoint_optimistic(next_cp, expected_revision=target_rev)
        self._buffers.pop(shift_batch, None)
        return StepCommitOutcome(
            shift_batch=shift_batch,
            version_id=active_rule.version_id,
            batch_key=batch_key,
            already_committed=False,
            checkpoint=saved,
            reduction=reduction,
            clip_outcome=clip_outcome,
            learning_rate=lr,
        )

    def apply_partial_direct(
        self,
        partial: PartialReduction,
        batch_key: str,
        expected_revision: int | None = None,
    ) -> StepCommitOutcome:
        """Stage a single partial reduction and immediately commit it."""
        self.stage_partial(partial)
        return self.flush_and_commit(
            shift_batch=partial.shift_batch,
            batch_key=batch_key,
            expected_revision=expected_revision,
        )

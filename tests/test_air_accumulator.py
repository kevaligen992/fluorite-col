"""Unit tests for air_accumulator microbatch stepping, clipping, and decay."""

from __future__ import annotations

import math
import unittest

from fluorite_col.air_accumulator import (
    AirAccumulatorService,
    StaleVersionAccumulatorError,
)
from fluorite_col.concentrate_db import (
    ConcentrateStoreService,
    ReagentRuleVersion,
    ZERO_WEIGHTS,
)
from fluorite_col.froth_reducer import FrothReducerService
from fluorite_col.pulp_sharding import PulpSample
from fluorite_col.reagent_align import ReagentAlignService


def _samples(count: int, collector_offset: float = 0.0) -> list[PulpSample]:
    return [
        PulpSample(
            sample_id=f"SMP-{i:03d}",
            cell_no=f"CELL-{(i % 3) + 1:02d}",
            shift_batch="SHIFT-A",
            ts_ms=1000 + i * 10,
            collector_gpt=420.0 + collector_offset + (i - 3) * 8.0,
            pulp_ph=9.2 + ((i % 3) - 1) * 0.2,
            air_lpm=36.0 + ((i % 4) - 1.5) * 1.5,
            caf2_pct=95.0 + ((i % 2) - 0.5) * 0.8,
            sio2_pct=1.6 + (i % 3) * 0.3,
            caco3_pct=2.1 + (i % 2) * 0.4,
        )
        for i in range(count)
    ]


class TestAirAccumulator(unittest.TestCase):
    def setUp(self) -> None:
        self.store = ConcentrateStoreService(":memory:", bootstrap_default=True)
        self.aligner = ReagentAlignService()
        self.reducer = FrothReducerService()
        self.acc = AirAccumulatorService(self.store, self.reducer)

    def tearDown(self) -> None:
        self.store.close()

    def test_microbatch_accumulation_equals_single_full_batch_step(self) -> None:
        rule = self.store.get_active_rule_version()
        assert rule is not None
        data = _samples(12)

        # Accumulate 4 microbatches of 3 samples each
        for start in range(0, 12, 3):
            aligned = self.aligner.align_samples(data[start : start + 3], "SHIFT-A", rule)
            part = self.reducer.reduce_batch(aligned, ZERO_WEIGHTS)
            self.acc.stage_partial(part)
        micro_out = self.acc.flush_and_commit("SHIFT-A", batch_key="step-micro")

        # Compare against fresh store doing one full batch
        store2 = ConcentrateStoreService(":memory:", bootstrap_default=True)
        acc2 = AirAccumulatorService(store2, self.reducer)
        full_aligned = self.aligner.align_samples(data, "SHIFT-A", rule)
        full_part = self.reducer.reduce_batch(full_aligned, ZERO_WEIGHTS)
        full_out = acc2.apply_partial_direct(full_part, batch_key="step-full")
        store2.close()

        self.assertEqual(micro_out.checkpoint.weights, full_out.checkpoint.weights)
        self.assertEqual(micro_out.checkpoint.step_count, 1)

    def test_global_l2_clipping_bounds_large_gradient_safely(self) -> None:
        tight_rule = ReagentRuleVersion("rule-tight", 420.0, 9.2, 36.0, 0.5, 0.05, 0.1)
        self.store.register_rule_version(tight_rule, activate=True)
        extreme = [
            PulpSample("S-BIG", "CELL-01", "SHIFT-A", 1000, 800.0, 13.5, 90.0, 80.0, 45.0, 40.0)
        ]
        aligned = self.aligner.align_samples(extreme, "SHIFT-A", tight_rule)
        part = self.reducer.reduce_batch(aligned, ZERO_WEIGHTS)
        outcome = self.acc.apply_partial_direct(part, batch_key="step-clip")
        self.assertTrue(outcome.clip_outcome.was_clipped)
        self.assertAlmostEqual(outcome.clip_outcome.clipped_norm, 0.5, places=9)
        self.assertTrue(all(math.isfinite(w) for w in outcome.checkpoint.weights))

    def test_grade_decay_learning_rate_monotonically_decreases_to_floor(self) -> None:
        rule = ReagentRuleVersion("rule-decay", 420.0, 9.2, 36.0, 5.0, 1.0, 0.1)
        self.store.register_rule_version(rule, activate=True)
        data = _samples(4)
        lrs: list[float] = []
        for step in range(4):
            cp = self.store.get_or_init_checkpoint("SHIFT-A", rule.version_id)
            aligned = self.aligner.align_samples(data, "SHIFT-A", rule)
            part = self.reducer.reduce_batch(aligned, cp.weights)
            out = self.acc.apply_partial_direct(part, batch_key=f"step-{step}")
            lrs.append(out.learning_rate)
        self.assertGreater(lrs[0], lrs[1])
        self.assertGreater(lrs[1], lrs[2])
        self.assertGreater(lrs[2], lrs[3])
        self.assertGreaterEqual(lrs[-1], 1e-6)

    def test_stale_version_partial_rejected_by_accumulator(self) -> None:
        v2 = ReagentRuleVersion("rule-v2", 430.0, 9.3, 37.0, 2.5, 0.05, 0.08)
        self.store.register_rule_version(v2, activate=True)
        stale_partial = self.reducer.create_identity("SHIFT-A", "rule-v1")
        with self.assertRaises(StaleVersionAccumulatorError):
            self.acc.stage_partial(stale_partial)

    def test_idempotent_batch_key_replay_does_not_double_step(self) -> None:
        rule = self.store.get_active_rule_version()
        assert rule is not None
        aligned = self.aligner.align_samples(_samples(6), "SHIFT-A", rule)
        part = self.reducer.reduce_batch(aligned, ZERO_WEIGHTS)

        first = self.acc.apply_partial_direct(part, batch_key="idemp-001")
        second = self.acc.apply_partial_direct(part, batch_key="idemp-001")
        self.assertFalse(first.already_committed)
        self.assertTrue(second.already_committed)
        self.assertEqual(first.checkpoint.weights, second.checkpoint.weights)
        self.assertEqual(second.checkpoint.step_count, 1)

    def test_empty_valid_count_step_preserves_weights_and_step_count(self) -> None:
        empty_partial = self.reducer.create_identity("SHIFT-A", "rule-v1")
        out = self.acc.apply_partial_direct(empty_partial, batch_key="empty-001")
        self.assertEqual(out.checkpoint.weights, ZERO_WEIGHTS)
        self.assertEqual(out.checkpoint.step_count, 0)


if __name__ == "__main__":
    unittest.main()

"""Unit tests for ore_reconcile five-mode equivalence, fault replay, and benchmark."""

from __future__ import annotations

import unittest

from fluorite_col.concentrate_db import ConcentrateStoreService, ZERO_WEIGHTS
from fluorite_col.ore_reconcile import OreReconcileService
from fluorite_col.pulp_sharding import ShiftWindowSpec


class TestOreReconcile(unittest.TestCase):
    def setUp(self) -> None:
        self.store = ConcentrateStoreService(":memory:", bootstrap_default=True)
        self.svc = OreReconcileService(self.store)
        self.start_ms = 1_700_000_000_000
        self.window = ShiftWindowSpec("SHIFT-20261211-A", self.start_ms, self.start_ms + 10_000)

    def tearDown(self) -> None:
        self.store.close()

    def test_five_mode_equivalence_passes_with_zero_delta(self) -> None:
        samples = self.svc.generate_sample_stream(
            count=24, shift_batch="SHIFT-20261211-A", window_start_ms=self.start_ms
        )
        report = self.svc.verify_five_mode_equivalence(samples, self.window, microbatch_size=5)
        self.assertTrue(report.passed)
        self.assertTrue(report.all_digests_equal)
        self.assertEqual(report.max_grad_delta, 0.0)
        self.assertEqual(report.max_weight_delta, 0.0)
        self.assertEqual(len(report.mode_digests), 5)

    def test_version_swap_replay_rejects_stale_batch_without_pollution(self) -> None:
        samples = self.svc.generate_sample_stream(
            count=16, shift_batch="SHIFT-20261211-A", window_start_ms=self.start_ms
        )
        replay = self.svc.replay_version_swap_isolation(samples, self.window)
        self.assertEqual(replay.previous_version_id, "rule-v2")
        self.assertEqual(replay.active_version_id, "rule-v1")
        self.assertTrue(replay.stale_batch_rejected)
        self.assertTrue(replay.weights_unpolluted)
        self.assertEqual(replay.evicted_buffers, ("SHIFT-20261211-A",))

    def test_end_to_end_pipeline_quarantines_slime_cell_and_reconciles(self) -> None:
        samples = self.svc.generate_sample_stream(
            count=36,
            shift_batch="SHIFT-20261211-A",
            window_start_ms=self.start_ms,
            include_anomalies=True,
        )
        pre_cp = self.store.get_or_init_checkpoint("SHIFT-20261211-A", "rule-v1")
        outcome = self.svc.process_shift_batch(samples, self.window, batch_key="pipe-001")
        report = self.svc.build_reconciliation_report("SHIFT-20261211-A", pre_checkpoint=pre_cp)
        self.assertEqual(outcome.commit.checkpoint.step_count, 1)
        self.assertGreaterEqual(report.quarantined_cell_count, 1)
        self.assertEqual(report.post_revision, 1)
        self.assertEqual(len(report.reconcile_digest), 64)

    def test_reconciliation_digest_reflects_retracted_late_batch(self) -> None:
        samples = self.svc.generate_sample_stream(
            count=12,
            shift_batch="SHIFT-20261211-A",
            window_start_ms=self.start_ms,
            include_anomalies=False,
        )
        self.svc.process_shift_batch(samples, self.window, batch_key="late-001")
        before_retract = self.svc.build_reconciliation_report("SHIFT-20261211-A")
        self.svc.gate.retract_late_xrf_batch("late-001")
        after_retract = self.svc.build_reconciliation_report("SHIFT-20261211-A")

        self.assertEqual(before_retract.retracted_batch_count, 0)
        self.assertEqual(after_retract.retracted_batch_count, 1)
        self.assertNotEqual(before_retract.reconcile_digest, after_retract.reconcile_digest)

    def test_linear_benchmark_reports_throughput_p95_and_peak_memory(self) -> None:
        bench = self.svc.run_linear_benchmark(items=200, batch_size=32)
        self.assertEqual(bench.items, 200)
        self.assertGreater(bench.items_per_sec, 0.0)
        self.assertGreaterEqual(bench.p95_latency_ms, 0.0)
        self.assertGreater(bench.peak_memory_kb, 0.0)
        self.assertLess(bench.double_n_time_ratio, 5.0)

    def test_pipeline_handles_all_out_of_window_stream_gracefully(self) -> None:
        samples = self.svc.generate_sample_stream(
            count=6, shift_batch="OTHER-SHIFT", window_start_ms=self.start_ms
        )
        outcome = self.svc.process_shift_batch(samples, self.window, batch_key="empty-win")
        self.assertEqual(outcome.sharding.valid_count, 0)
        self.assertEqual(outcome.sharding.out_of_window_count, 6)
        self.assertEqual(outcome.commit.checkpoint.weights, ZERO_WEIGHTS)


if __name__ == "__main__":
    unittest.main()

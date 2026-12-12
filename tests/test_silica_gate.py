"""Unit tests for silica_gate drift policies, slime quarantine, and rollback guard."""

from __future__ import annotations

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
from fluorite_col.froth_reducer import FinalizedReduction, FrothReducerService
from fluorite_col.pulp_sharding import PulpSample
from fluorite_col.reagent_align import ReagentAlignService
from fluorite_col.silica_gate import DriftPolicyConfig, SilicaGateService


class TestSilicaGate(unittest.TestCase):
    def setUp(self) -> None:
        self.store = ConcentrateStoreService(":memory:", bootstrap_default=True)
        self.reducer = FrothReducerService()
        self.aligner = ReagentAlignService()
        self.acc = AirAccumulatorService(self.store, self.reducer)
        self.gate = SilicaGateService(
            self.store, self.acc, policy=DriftPolicyConfig(slime_cell_threshold=2.5)
        )

    def tearDown(self) -> None:
        self.store.close()

    def test_muddied_cell_quarantined_and_downweighted_in_store(self) -> None:
        residuals = {
            "CELL-01": (1.1, 1.4),
            "CELL-02": (1.2, 1.5),
            "CELL-03": (1.15, 1.45),
            "CELL-04": (3.8, 3.2),
            "CELL-05": (8.5, 7.5),
        }
        weights, scores = self.gate.assess_and_quarantine_cells("SHIFT-A", "rule-v1", residuals)
        actions = {s.cell_no: s.action for s in scores}
        self.assertEqual(actions["CELL-01"], "accept")
        self.assertEqual(actions["CELL-02"], "accept")
        self.assertEqual(actions["CELL-03"], "accept")
        self.assertEqual(actions["CELL-04"], "downweight")
        self.assertEqual(actions["CELL-05"], "quarantine")
        self.assertEqual(weights["CELL-04"], self.gate.policy.downweight_factor)
        self.assertEqual(weights["CELL-05"], 0.0)

        persisted = self.store.list_quarantined_cells("SHIFT-A")
        self.assertEqual({q.cell_no for q in persisted}, {"CELL-04", "CELL-05"})

    def test_inter_batch_drift_gate_flags_excess_sio2_and_grad_l2(self) -> None:
        prior = self.store.get_or_init_checkpoint("SHIFT-A", "rule-v1")
        # Advance step_count to 1 via optimistic save so drift is evaluated against prior
        prior = self.store.save_checkpoint_optimistic(
            type(prior)(
                shift_batch=prior.shift_batch,
                version_id=prior.version_id,
                revision=prior.revision,
                step_count=1,
                weights=prior.weights,
                residual_sio2=1.2,
                residual_caco3=1.5,
                digest=prior.digest,
            ),
            expected_revision=0,
        )
        drifted = FinalizedReduction(
            shift_batch="SHIFT-A",
            version_id="rule-v1",
            mean_grad=(10.0, 10.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            mean_loss=12.0,
            mean_sio2_residual=6.5,
            mean_caco3_residual=2.0,
            effective_weight=4.0,
            valid_count=4,
            masked_count=0,
            reduction_digest="abc",
        )
        verdict = self.gate.evaluate_batch_drift(drifted, prior)
        self.assertFalse(verdict.passed)
        self.assertIn("sio2_drift", verdict.reason)
        self.assertIn("grad_l2", verdict.reason)

    def test_late_xrf_batch_retraction_restores_pre_batch_weights(self) -> None:
        rule = self.store.get_active_rule_version()
        assert rule is not None
        sample = PulpSample("S-LATE", "CELL-01", "SHIFT-A", 1000, 470.0, 9.6, 40.0, 93.0, 3.0, 2.5)
        aligned = self.aligner.align_samples([sample], "SHIFT-A", rule)
        part = self.reducer.reduce_batch(aligned, ZERO_WEIGHTS)
        commit = self.acc.apply_partial_direct(part, batch_key="late-xrf-001")
        self.assertNotEqual(commit.checkpoint.weights, ZERO_WEIGHTS)
        self.assertEqual(commit.checkpoint.step_count, 1)

        retracted = self.gate.retract_late_xrf_batch("late-xrf-001")
        self.assertTrue(retracted.retracted)
        self.assertEqual(retracted.restored_step_count, 0)
        self.assertEqual(retracted.restored_weights, ZERO_WEIGHTS)
        cp_after = self.store.get_checkpoint("SHIFT-A")
        assert cp_after is not None
        self.assertEqual(cp_after.weights, ZERO_WEIGHTS)
        self.assertEqual(cp_after.revision, 2)

    def test_retracting_unknown_batch_returns_false_cleanly(self) -> None:
        res = self.gate.retract_late_xrf_batch("nonexistent-batch")
        self.assertFalse(res.retracted)
        self.assertEqual(res.shift_batch, "")

    def test_guarded_rollback_evicts_inflight_accumulator_buffers(self) -> None:
        v2 = ReagentRuleVersion("rule-v2", 435.0, 9.3, 38.0, 2.5, 0.05, 0.08)
        self.store.register_rule_version(v2, activate=True)
        part_v2 = self.reducer.create_identity("SHIFT-A", "rule-v2")
        self.acc.stage_partial(part_v2)
        self.assertIsNotNone(self.acc.get_buffer("SHIFT-A"))

        res = self.gate.guarded_rollback_version("rule-v1", reason="drift_spike")
        self.assertEqual(res.rollback.active_version_id, "rule-v1")
        self.assertEqual(res.evicted_buffers, ("SHIFT-A",))
        self.assertIsNone(self.acc.get_buffer("SHIFT-A"))
        with self.assertRaises(StaleVersionAccumulatorError):
            self.acc.stage_partial(part_v2)

    def test_normal_cells_remain_full_weight_and_pass_drift_gate(self) -> None:
        residuals = {"CELL-01": (1.1, 1.3), "CELL-02": (1.3, 1.4), "CELL-03": (1.2, 1.5)}
        weights, scores = self.gate.assess_and_quarantine_cells("SHIFT-B", "rule-v1", residuals)
        self.assertTrue(all(w == 1.0 for w in weights.values()))
        self.assertTrue(all(s.action == "accept" for s in scores))
        self.assertEqual(len(self.store.list_quarantined_cells("SHIFT-B")), 0)


if __name__ == "__main__":
    unittest.main()

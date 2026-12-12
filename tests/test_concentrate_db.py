"""Unit tests for concentrate_db SQLite WAL persistence, locks, and versions."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from fluorite_col.concentrate_db import (
    BatchDigestConflictError,
    ConcentrateCheckpoint,
    ConcentrateStoreService,
    InactiveVersionError,
    QuarantinedCellRecord,
    ReagentRuleVersion,
    RevisionConflictError,
    ZERO_WEIGHTS,
)


class TestConcentrateDb(unittest.TestCase):
    def setUp(self) -> None:
        self.store = ConcentrateStoreService(":memory:", bootstrap_default=True)

    def tearDown(self) -> None:
        self.store.close()

    def test_wal_mode_enabled_on_file_database(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "fluorite_test.db")
            disk_store = ConcentrateStoreService(db_path=db_file, bootstrap_default=True)
            try:
                self.assertEqual(disk_store.journal_mode.lower(), "wal")
                active = disk_store.get_active_rule_version()
                self.assertIsNotNone(active)
                assert active is not None
                self.assertEqual(active.version_id, "rule-v1")
            finally:
                disk_store.close()

    def test_optimistic_lock_rejects_stale_checkpoint_revision(self) -> None:
        cp0 = self.store.get_or_init_checkpoint("SHIFT-A", "rule-v1")
        self.assertEqual(cp0.revision, 0)
        updated = ConcentrateCheckpoint(
            shift_batch="SHIFT-A",
            version_id="rule-v1",
            revision=0,
            step_count=1,
            weights=(0.1,) * 8,
            residual_sio2=1.1,
            residual_caco3=1.4,
            digest=cp0.digest,
        )
        cp1 = self.store.save_checkpoint_optimistic(updated, expected_revision=0)
        self.assertEqual(cp1.revision, 1)
        with self.assertRaises(RevisionConflictError):
            self.store.save_checkpoint_optimistic(updated, expected_revision=0)

    def test_idempotent_commit_accepts_same_digest_and_rejects_conflict(self) -> None:
        first = self.store.commit_batch_idempotent(
            batch_key="batch-01",
            shift_batch="SHIFT-A",
            version_id="rule-v1",
            sample_count=10,
            digest="digest-aaa",
            pre_weights=ZERO_WEIGHTS,
            pre_step_count=0,
        )
        self.assertFalse(first.already_committed)

        replay = self.store.commit_batch_idempotent(
            batch_key="batch-01",
            shift_batch="SHIFT-A",
            version_id="rule-v1",
            sample_count=10,
            digest="digest-aaa",
            pre_weights=ZERO_WEIGHTS,
            pre_step_count=0,
        )
        self.assertTrue(replay.already_committed)

        with self.assertRaises(BatchDigestConflictError):
            self.store.commit_batch_idempotent(
                batch_key="batch-01",
                shift_batch="SHIFT-A",
                version_id="rule-v1",
                sample_count=10,
                digest="digest-bbb",
                pre_weights=ZERO_WEIGHTS,
                pre_step_count=0,
            )

    def test_version_rollback_invalidates_old_version_checkpoints(self) -> None:
        v2 = ReagentRuleVersion("rule-v2", 440.0, 9.5, 39.0, 2.0, 0.04, 0.07)
        self.store.register_rule_version(v2, activate=True)
        self.store.get_or_init_checkpoint("SHIFT-V2", "rule-v2")

        rb = self.store.rollback_rule_version("rule-v1", reason="reagent_overshoot")
        self.assertEqual(rb.previous_version_id, "rule-v2")
        self.assertEqual(rb.active_version_id, "rule-v1")
        self.assertEqual(rb.invalidated_shifts, ("SHIFT-V2",))
        self.assertIsNone(self.store.get_checkpoint("SHIFT-V2"))
        old_rule = self.store.get_rule_version("rule-v2")
        assert old_rule is not None
        self.assertEqual(old_rule.status, "rolled_back")

    def test_inactive_version_checkpoint_access_raises(self) -> None:
        v2 = ReagentRuleVersion("rule-v2", 440.0, 9.5, 39.0, 2.0, 0.04, 0.07)
        self.store.register_rule_version(v2, activate=True)
        with self.assertRaises(InactiveVersionError):
            self.store.get_or_init_checkpoint("SHIFT-A", "rule-v1")

    def test_quarantined_cells_persist_and_list_by_shift(self) -> None:
        rec = QuarantinedCellRecord(
            quarantine_id="Q-1",
            shift_batch="SHIFT-A",
            cell_no="CELL-06",
            version_id="rule-v1",
            drift_score=6.4,
            reason="slime_overflow",
            weight_factor=0.0,
        )
        self.store.record_quarantined_cell(rec)
        listed = self.store.list_quarantined_cells("SHIFT-A")
        self.assertEqual(len(listed), 1)
        self.assertEqual(listed[0].cell_no, "CELL-06")
        self.assertEqual(listed[0].weight_factor, 0.0)


if __name__ == "__main__":
    unittest.main()

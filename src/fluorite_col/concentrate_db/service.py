"""Service facade for reagent rule versions, checkpoints, and batch ledger."""

from __future__ import annotations

import json
import time

from fluorite_col.concentrate_db.contracts import (
    BatchDigestConflictError,
    CommitBatchResult,
    CommittedBatchRecord,
    ConcentrateCheckpoint,
    InactiveVersionError,
    QuarantinedCellRecord,
    ReagentRuleVersion,
    RevisionConflictError,
    VersionNotFoundError,
    VersionRollbackRecord,
    ZERO_WEIGHTS,
    compute_checkpoint_digest,
    default_rule_version,
)
from fluorite_col.concentrate_db.ore_wal import OreWalEngine


class ConcentrateStoreService:
    """High-level transactional ledger for fluorite flotation state."""

    def __init__(self, db_path: str = ":memory:", bootstrap_default: bool = True) -> None:
        self._engine = OreWalEngine(db_path=db_path)
        if bootstrap_default and self.get_active_rule_version() is None:
            self.register_rule_version(default_rule_version("rule-v1"), activate=True)

    @property
    def journal_mode(self) -> str:
        return self._engine.journal_mode

    def close(self) -> None:
        self._engine.close()

    def register_rule_version(
        self, rule: ReagentRuleVersion, activate: bool = True
    ) -> ReagentRuleVersion:
        if rule.clip_norm <= 0.0 or rule.lr_init <= 0.0 or rule.decay_rate < 0.0:
            raise ValueError("clip_norm and lr_init must be positive; decay_rate >= 0")
        now_ms = rule.created_at or int(time.time() * 1000)
        status = "active" if activate else rule.status
        with self._engine.transaction() as cur:
            if activate:
                cur.execute("UPDATE reagent_rule_versions SET status = 'superseded' WHERE status = 'active'")
            cur.execute(
                "INSERT OR REPLACE INTO reagent_rule_versions "
                "(version_id, collector_base, ph_target, air_base, clip_norm, decay_rate, lr_init, status, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (rule.version_id, rule.collector_base, rule.ph_target, rule.air_base,
                 rule.clip_norm, rule.decay_rate, rule.lr_init, status, now_ms),
            )
        return ReagentRuleVersion(
            rule.version_id, rule.collector_base, rule.ph_target, rule.air_base,
            rule.clip_norm, rule.decay_rate, rule.lr_init, status, now_ms,
        )

    def get_active_rule_version(self) -> ReagentRuleVersion | None:
        row = self._engine.query_one(
            "SELECT * FROM reagent_rule_versions WHERE status = 'active' ORDER BY created_at DESC LIMIT 1"
        )
        return self._row_to_rule(row) if row is not None else None

    def get_rule_version(self, version_id: str) -> ReagentRuleVersion | None:
        row = self._engine.query_one(
            "SELECT * FROM reagent_rule_versions WHERE version_id = ?", (version_id,)
        )
        return self._row_to_rule(row) if row is not None else None

    def list_rule_versions(self) -> list[ReagentRuleVersion]:
        rows = self._engine.query_all(
            "SELECT * FROM reagent_rule_versions ORDER BY created_at ASC, version_id ASC"
        )
        return [self._row_to_rule(r) for r in rows]

    def rollback_rule_version(
        self, target_version_id: str, reason: str = "manual_rollback"
    ) -> VersionRollbackRecord:
        if self.get_rule_version(target_version_id) is None:
            raise VersionNotFoundError(f"Unknown rule version: {target_version_id}")
        current = self.get_active_rule_version()
        prev_id = current.version_id if current is not None else ""
        invalidated: list[str] = []
        with self._engine.transaction() as cur:
            if prev_id and prev_id != target_version_id:
                cur.execute("UPDATE reagent_rule_versions SET status = 'rolled_back' WHERE version_id = ?", (prev_id,))
                rows = cur.execute("SELECT shift_batch FROM concentrate_checkpoints WHERE version_id = ?", (prev_id,)).fetchall()
                invalidated = [str(r["shift_batch"]) for r in rows]
                cur.execute("DELETE FROM concentrate_checkpoints WHERE version_id = ?", (prev_id,))
            cur.execute("UPDATE reagent_rule_versions SET status = 'active' WHERE version_id = ?", (target_version_id,))
        return VersionRollbackRecord(prev_id, target_version_id, tuple(sorted(invalidated)), reason)

    def assert_active_version(self, version_id: str) -> ReagentRuleVersion:
        active = self.get_active_rule_version()
        if active is None or active.version_id != version_id:
            active_id = active.version_id if active is not None else "none"
            raise InactiveVersionError(f"Version '{version_id}' is inactive; active is '{active_id}'")
        return active

    def get_checkpoint(self, shift_batch: str) -> ConcentrateCheckpoint | None:
        row = self._engine.query_one("SELECT * FROM concentrate_checkpoints WHERE shift_batch = ?", (shift_batch,))
        return self._row_to_checkpoint(row) if row is not None else None

    def get_or_init_checkpoint(self, shift_batch: str, version_id: str) -> ConcentrateCheckpoint:
        self.assert_active_version(version_id)
        existing = self.get_checkpoint(shift_batch)
        if existing is not None:
            if existing.version_id != version_id:
                raise InactiveVersionError(f"Checkpoint '{shift_batch}' bound to '{existing.version_id}'")
            return existing
        now_ms = int(time.time() * 1000)
        digest = compute_checkpoint_digest(shift_batch, version_id, 0, ZERO_WEIGHTS)
        with self._engine.transaction() as cur:
            cur.execute(
                "INSERT OR IGNORE INTO concentrate_checkpoints "
                "(shift_batch, version_id, revision, step_count, weights_json, residual_sio2, residual_caco3, digest, updated_at) "
                "VALUES (?, ?, 0, 0, ?, 0.0, 0.0, ?, ?)",
                (shift_batch, version_id, json.dumps(list(ZERO_WEIGHTS)), digest, now_ms),
            )
        cp = self.get_checkpoint(shift_batch)
        assert cp is not None
        return cp

    def save_checkpoint_optimistic(
        self, checkpoint: ConcentrateCheckpoint, expected_revision: int
    ) -> ConcentrateCheckpoint:
        self.assert_active_version(checkpoint.version_id)
        new_rev = expected_revision + 1
        now_ms = checkpoint.updated_at or int(time.time() * 1000)
        digest = compute_checkpoint_digest(
            checkpoint.shift_batch, checkpoint.version_id, checkpoint.step_count, checkpoint.weights
        )
        with self._engine.transaction() as cur:
            cur.execute(
                "UPDATE concentrate_checkpoints SET version_id = ?, revision = ?, step_count = ?, "
                "weights_json = ?, residual_sio2 = ?, residual_caco3 = ?, digest = ?, updated_at = ? "
                "WHERE shift_batch = ? AND revision = ?",
                (checkpoint.version_id, new_rev, checkpoint.step_count, json.dumps(list(checkpoint.weights)),
                 checkpoint.residual_sio2, checkpoint.residual_caco3, digest, now_ms,
                 checkpoint.shift_batch, expected_revision),
            )
            if cur.rowcount != 1:
                raise RevisionConflictError(f"Revision mismatch for '{checkpoint.shift_batch}': expected {expected_revision}")
        return ConcentrateCheckpoint(
            checkpoint.shift_batch, checkpoint.version_id, new_rev, checkpoint.step_count,
            checkpoint.weights, checkpoint.residual_sio2, checkpoint.residual_caco3, digest, now_ms,
        )

    def commit_batch_idempotent(
        self, batch_key: str, shift_batch: str, version_id: str, sample_count: int,
        digest: str, pre_weights: tuple[float, ...], pre_step_count: int,
    ) -> CommitBatchResult:
        self.assert_active_version(version_id)
        now_ms = int(time.time() * 1000)
        with self._engine.transaction() as cur:
            row = cur.execute("SELECT * FROM committed_batches WHERE batch_key = ?", (batch_key,)).fetchone()
            if row is not None:
                if str(row["digest"]) != digest:
                    raise BatchDigestConflictError(f"Batch '{batch_key}' committed with conflicting digest")
                return CommitBatchResult(True, self._row_to_batch(row))
            cur.execute(
                "INSERT INTO committed_batches "
                "(batch_key, shift_batch, version_id, sample_count, digest, pre_weights_json, pre_step_count, retracted, committed_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)",
                (batch_key, shift_batch, version_id, sample_count, digest,
                 json.dumps(list(pre_weights)), pre_step_count, now_ms),
            )
        rec = CommittedBatchRecord(
            batch_key, shift_batch, version_id, sample_count, digest, pre_weights, pre_step_count, False, now_ms
        )
        return CommitBatchResult(False, rec)

    def retract_committed_batch(self, batch_key: str) -> CommittedBatchRecord | None:
        with self._engine.transaction() as cur:
            if cur.execute("SELECT 1 FROM committed_batches WHERE batch_key = ?", (batch_key,)).fetchone() is None:
                return None
            cur.execute("UPDATE committed_batches SET retracted = 1 WHERE batch_key = ?", (batch_key,))
            updated = cur.execute("SELECT * FROM committed_batches WHERE batch_key = ?", (batch_key,)).fetchone()
        return self._row_to_batch(updated) if updated is not None else None

    def list_committed_batches(self, shift_batch: str) -> list[CommittedBatchRecord]:
        rows = self._engine.query_all(
            "SELECT * FROM committed_batches WHERE shift_batch = ? ORDER BY committed_at ASC, batch_key ASC",
            (shift_batch,),
        )
        return [self._row_to_batch(r) for r in rows]

    def record_quarantined_cell(self, record: QuarantinedCellRecord) -> QuarantinedCellRecord:
        now_ms = record.created_at or int(time.time() * 1000)
        with self._engine.transaction() as cur:
            cur.execute(
                "INSERT OR REPLACE INTO quarantined_cells "
                "(quarantine_id, shift_batch, cell_no, version_id, drift_score, reason, weight_factor, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (record.quarantine_id, record.shift_batch, record.cell_no, record.version_id,
                 record.drift_score, record.reason, record.weight_factor, now_ms),
            )
        return QuarantinedCellRecord(
            record.quarantine_id, record.shift_batch, record.cell_no, record.version_id,
            record.drift_score, record.reason, record.weight_factor, now_ms,
        )

    def list_quarantined_cells(self, shift_batch: str) -> list[QuarantinedCellRecord]:
        rows = self._engine.query_all(
            "SELECT * FROM quarantined_cells WHERE shift_batch = ? ORDER BY created_at ASC, quarantine_id ASC",
            (shift_batch,),
        )
        return [
            QuarantinedCellRecord(
                str(r["quarantine_id"]), str(r["shift_batch"]), str(r["cell_no"]), str(r["version_id"]),
                float(r["drift_score"]), str(r["reason"]), float(r["weight_factor"]), int(r["created_at"]),
            )
            for r in rows
        ]

    @staticmethod
    def _row_to_rule(row: object) -> ReagentRuleVersion:
        return ReagentRuleVersion(
            str(row["version_id"]), float(row["collector_base"]), float(row["ph_target"]),
            float(row["air_base"]), float(row["clip_norm"]), float(row["decay_rate"]),
            float(row["lr_init"]), str(row["status"]), int(row["created_at"]),
        )

    @staticmethod
    def _row_to_checkpoint(row: object) -> ConcentrateCheckpoint:
        return ConcentrateCheckpoint(
            str(row["shift_batch"]), str(row["version_id"]), int(row["revision"]), int(row["step_count"]),
            tuple(float(v) for v in json.loads(str(row["weights_json"]))),
            float(row["residual_sio2"]), float(row["residual_caco3"]), str(row["digest"]), int(row["updated_at"]),
        )

    @staticmethod
    def _row_to_batch(row: object) -> CommittedBatchRecord:
        return CommittedBatchRecord(
            str(row["batch_key"]), str(row["shift_batch"]), str(row["version_id"]), int(row["sample_count"]),
            str(row["digest"]), tuple(float(v) for v in json.loads(str(row["pre_weights_json"]))),
            int(row["pre_step_count"]), bool(int(row["retracted"])), int(row["committed_at"]),
        )

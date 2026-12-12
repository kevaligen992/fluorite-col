"""SQLite WAL storage engine for fluorite flotation checkpoints and rules."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sqlite3
import threading
from typing import Iterator

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS reagent_rule_versions (
    version_id TEXT PRIMARY KEY, collector_base REAL NOT NULL, ph_target REAL NOT NULL,
    air_base REAL NOT NULL, clip_norm REAL NOT NULL, decay_rate REAL NOT NULL,
    lr_init REAL NOT NULL, status TEXT NOT NULL, created_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS concentrate_checkpoints (
    shift_batch TEXT PRIMARY KEY, version_id TEXT NOT NULL, revision INTEGER NOT NULL,
    step_count INTEGER NOT NULL, weights_json TEXT NOT NULL, residual_sio2 REAL NOT NULL,
    residual_caco3 REAL NOT NULL, digest TEXT NOT NULL, updated_at INTEGER NOT NULL,
    FOREIGN KEY (version_id) REFERENCES reagent_rule_versions(version_id)
);
CREATE TABLE IF NOT EXISTS committed_batches (
    batch_key TEXT PRIMARY KEY, shift_batch TEXT NOT NULL, version_id TEXT NOT NULL,
    sample_count INTEGER NOT NULL, digest TEXT NOT NULL, pre_weights_json TEXT NOT NULL,
    pre_step_count INTEGER NOT NULL, retracted INTEGER NOT NULL DEFAULT 0,
    committed_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS quarantined_cells (
    quarantine_id TEXT PRIMARY KEY, shift_batch TEXT NOT NULL, cell_no TEXT NOT NULL,
    version_id TEXT NOT NULL, drift_score REAL NOT NULL, reason TEXT NOT NULL,
    weight_factor REAL NOT NULL, created_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_committed_shift ON committed_batches(shift_batch);
CREATE INDEX IF NOT EXISTS idx_quarantine_shift ON quarantined_cells(shift_batch, cell_no);
"""


class OreWalEngine:
    """Thread-safe SQLite WAL connection and transaction coordinator."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._configure_pragmas()
        with self._lock:
            self._conn.executescript(SCHEMA_SQL)

    def _configure_pragmas(self) -> None:
        cur = self._conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON;")
        if self._db_path != ":memory:":
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.execute("PRAGMA busy_timeout=5000;")
        cur.close()

    @property
    def journal_mode(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]) if row else "unknown"

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Cursor]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE;")
            try:
                yield cur
                self._conn.execute("COMMIT;")
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise
            finally:
                cur.close()

    def query_one(self, sql: str, params: tuple[object, ...] = ()) -> sqlite3.Row | None:
        with self._lock:
            return self._conn.execute(sql, params).fetchone()

    def query_all(self, sql: str, params: tuple[object, ...] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return list(self._conn.execute(sql, params).fetchall())

    def close(self) -> None:
        with self._lock:
            self._conn.close()

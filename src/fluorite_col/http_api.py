"""Standard-library HTTP API server for fluorite flotation gradient alignment."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import parse_qs, urlparse

from fluorite_col.air_accumulator import StaleVersionAccumulatorError
from fluorite_col.concentrate_db import (
    BatchDigestConflictError,
    ConcentrateStoreService,
    InactiveVersionError,
    RevisionConflictError,
    VersionNotFoundError,
)
from fluorite_col.ore_reconcile import OreReconcileService
from fluorite_col.pulp_sharding import PulpSample, ShiftWindowSpec, WindowBoundaryError

REGISTERED_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Service health and active rule version"},
    {"method": "GET", "path": "/routes", "summary": "List registered API routes"},
    {"method": "POST", "path": "/api/cells/batches", "summary": "Submit flotation cell microbatch"},
    {"method": "GET", "path": "/api/cells/checkpoints", "summary": "Query shift concentrate checkpoint"},
    {"method": "POST", "path": "/api/cells/versions/rollback", "summary": "Rollback active reagent rule version"},
    {"method": "POST", "path": "/api/cells/reconcile", "summary": "Generate shift reconciliation audit"},
)


class FluoriteApiApp:
    """Pure-Python JSON router delegating to the flotation reconciliation pipeline."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._store = ConcentrateStoreService(db_path=db_path, bootstrap_default=True)
        self._pipeline = OreReconcileService(self._store)

    @property
    def store(self) -> ConcentrateStoreService:
        return self._store

    @property
    def pipeline(self) -> OreReconcileService:
        return self._pipeline

    def close(self) -> None:
        self._store.close()

    def dispatch(
        self, method: str, raw_path: str, body: bytes = b""
    ) -> tuple[int, dict[str, Any]]:
        """Dispatch an HTTP method/path pair and return (status_code, payload_dict)."""
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)

        if method == "GET" and path == "/healthz":
            active = self._store.get_active_rule_version()
            return 200, {
                "status": "ok",
                "active_version": active.version_id if active else "none",
                "journal_mode": self._store.journal_mode,
            }

        if method == "GET" and path == "/routes":
            return 200, {"routes": list(REGISTERED_ROUTES)}

        if method == "GET" and path == "/api/cells/checkpoints":
            return self._handle_get_checkpoint(query)

        if method == "POST" and path == "/api/cells/batches":
            return self._handle_post_batch(body)

        if method == "POST" and path == "/api/cells/versions/rollback":
            return self._handle_rollback(body)

        if method == "POST" and path == "/api/cells/reconcile":
            return self._handle_reconcile(body)

        return 404, {"error": f"Route not found: {method} {path}"}

    @staticmethod
    def _parse_json(body: bytes) -> dict[str, Any]:
        if not body:
            return {}
        data = json.loads(body.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON request body must be an object")
        return data

    def _handle_get_checkpoint(
        self, query: dict[str, list[str]]
    ) -> tuple[int, dict[str, Any]]:
        shift_vals = query.get("shift_batch", [])
        if not shift_vals or not shift_vals[0]:
            return 400, {"error": "Missing required query parameter: shift_batch"}
        cp = self._store.get_checkpoint(shift_vals[0])
        if cp is None:
            return 404, {"error": f"Checkpoint not found for shift '{shift_vals[0]}'"}
        return 200, {
            "shift_batch": cp.shift_batch,
            "version_id": cp.version_id,
            "revision": cp.revision,
            "step_count": cp.step_count,
            "weights": list(cp.weights),
            "residual_sio2": cp.residual_sio2,
            "residual_caco3": cp.residual_caco3,
            "digest": cp.digest,
        }

    def _handle_post_batch(self, body: bytes) -> tuple[int, dict[str, Any]]:
        try:
            payload = self._parse_json(body)
            shift_batch = str(payload["shift_batch"])
            batch_key = str(payload["batch_key"])
            window = ShiftWindowSpec(
                shift_batch=shift_batch,
                window_start_ms=int(payload["window_start_ms"]),
                window_end_ms=int(payload["window_end_ms"]),
            )
            raw_samples = payload.get("samples", [])
            if not isinstance(raw_samples, list):
                raise ValueError("samples must be a list")
            samples = [
                PulpSample(
                    sample_id=str(item["sample_id"]),
                    cell_no=str(item["cell_no"]),
                    shift_batch=str(item.get("shift_batch", shift_batch)),
                    ts_ms=int(item["ts_ms"]),
                    collector_gpt=float(item["collector_gpt"]),
                    pulp_ph=float(item["pulp_ph"]),
                    air_lpm=float(item["air_lpm"]),
                    caf2_pct=float(item["caf2_pct"]),
                    sio2_pct=float(item["sio2_pct"]),
                    caco3_pct=float(item["caco3_pct"]),
                    is_padding=bool(item.get("is_padding", False)),
                    tube_blocked=bool(item.get("tube_blocked", False)),
                )
                for item in raw_samples
            ]
            expected_rev = payload.get("expected_revision")
            expected_int = int(expected_rev) if expected_rev is not None else None
            outcome = self._pipeline.process_shift_batch(
                samples=samples,
                window=window,
                batch_key=batch_key,
                expected_revision=expected_int,
            )
        except (KeyError, TypeError, ValueError, WindowBoundaryError, json.JSONDecodeError) as exc:
            return 400, {"error": str(exc)}
        except (
            RevisionConflictError,
            BatchDigestConflictError,
            InactiveVersionError,
            StaleVersionAccumulatorError,
        ) as exc:
            return 409, {"error": str(exc)}

        cp = outcome.commit.checkpoint
        return 200, {
            "shift_batch": outcome.shift_batch,
            "version_id": outcome.version_id,
            "batch_key": outcome.batch_key,
            "already_committed": outcome.commit.already_committed,
            "valid_count": outcome.sharding.valid_count,
            "out_of_window_count": outcome.sharding.out_of_window_count,
            "drift_passed": outcome.drift_decision.passed,
            "drift_reason": outcome.drift_decision.reason,
            "revision": cp.revision,
            "step_count": cp.step_count,
            "checkpoint_digest": cp.digest,
        }

    def _handle_rollback(self, body: bytes) -> tuple[int, dict[str, Any]]:
        try:
            payload = self._parse_json(body)
            target_id = str(payload["target_version_id"])
            reason = str(payload.get("reason", "api_rollback"))
            res = self._pipeline.gate.guarded_rollback_version(target_id, reason=reason)
        except (KeyError, ValueError, json.JSONDecodeError) as exc:
            return 400, {"error": str(exc)}
        except VersionNotFoundError as exc:
            return 404, {"error": str(exc)}

        return 200, {
            "previous_version_id": res.rollback.previous_version_id,
            "active_version_id": res.rollback.active_version_id,
            "invalidated_shifts": list(res.rollback.invalidated_shifts),
            "evicted_buffers": list(res.evicted_buffers),
            "reason": res.rollback.reason,
        }

    def _handle_reconcile(self, body: bytes) -> tuple[int, dict[str, Any]]:
        try:
            payload = self._parse_json(body)
            shift_batch = str(payload["shift_batch"])
        except (KeyError, ValueError, json.JSONDecodeError) as exc:
            return 400, {"error": str(exc)}

        report = self._pipeline.build_reconciliation_report(shift_batch)
        return 200, {
            "shift_batch": report.shift_batch,
            "active_version_id": report.active_version_id,
            "post_revision": report.post_revision,
            "post_step_count": report.post_step_count,
            "committed_batch_count": report.committed_batch_count,
            "retracted_batch_count": report.retracted_batch_count,
            "quarantined_cell_count": report.quarantined_cell_count,
            "residual_sio2": report.residual_sio2,
            "residual_caco3": report.residual_caco3,
            "checkpoint_digest": report.checkpoint_digest,
            "reconcile_digest": report.reconcile_digest,
        }


def create_http_server(
    app: FluoriteApiApp, host: str = "127.0.0.1", port: int = 18615
) -> ThreadingHTTPServer:
    """Create a multi-threaded stdlib HTTP server bound to the given host and port."""

    class _Handler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, data: dict[str, Any]) -> None:
            encoded = json.dumps(data, sort_keys=True).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            status, payload = app.dispatch("GET", self.path)
            self._send_json(status, payload)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b""
            status, payload = app.dispatch("POST", self.path, body)
            self._send_json(status, payload)

        def log_message(self, format: str, *args: object) -> None:
            return

    return ThreadingHTTPServer((host, port), _Handler)

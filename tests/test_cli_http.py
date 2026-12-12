"""Integration tests for CLI commands and stdlib HTTP API endpoints."""

from __future__ import annotations

import io
import json
import threading
import unittest
from unittest.mock import patch
import urllib.request

from fluorite_col.cli import main as cli_main
from fluorite_col.concentrate_db import ReagentRuleVersion
from fluorite_col.http_api import FluoriteApiApp, create_http_server


class TestCliAndHttp(unittest.TestCase):
    def test_cli_demo_outputs_structured_json(self) -> None:
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            code = cli_main(["demo"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["command"], "demo")
        self.assertEqual(data["active_version"], "rule-v1")
        self.assertGreaterEqual(data["quarantine_count"], 1)
        self.assertEqual(data["out_of_window_rejected"], 1)
        self.assertEqual(len(data["reconcile_digest"]), 64)

    def test_cli_bench_outputs_throughput_and_memory_json(self) -> None:
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            code = cli_main(["bench", "--items", "200", "--batch-size", "32"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["command"], "bench")
        self.assertEqual(data["items"], 200)
        self.assertGreater(data["items_per_sec"], 0.0)
        self.assertGreater(data["peak_memory_kb"], 0.0)

    def test_cli_fault_replay_confirms_equivalence_and_isolation(self) -> None:
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            code = cli_main(["fault-replay"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["five_mode_equivalence"]["passed"])
        self.assertEqual(data["five_mode_equivalence"]["max_grad_delta"], 0.0)
        self.assertTrue(data["version_swap_isolation"]["stale_batch_rejected"])
        self.assertTrue(data["version_swap_isolation"]["weights_unpolluted"])

    def test_http_dispatch_batch_checkpoint_and_reconcile_flow(self) -> None:
        app = FluoriteApiApp(":memory:")
        try:
            payload = {
                "shift_batch": "SHIFT-HTTP-1",
                "batch_key": "http-batch-001",
                "window_start_ms": 1000,
                "window_end_ms": 5000,
                "samples": [
                    {
                        "sample_id": "S-1",
                        "cell_no": "CELL-01",
                        "ts_ms": 1500,
                        "collector_gpt": 425.0,
                        "pulp_ph": 9.25,
                        "air_lpm": 36.5,
                        "caf2_pct": 95.3,
                        "sio2_pct": 1.3,
                        "caco3_pct": 1.8,
                    },
                    {
                        "sample_id": "S-2",
                        "cell_no": "CELL-02",
                        "ts_ms": 1600,
                        "collector_gpt": 415.0,
                        "pulp_ph": 9.15,
                        "air_lpm": 35.5,
                        "caf2_pct": 95.6,
                        "sio2_pct": 1.2,
                        "caco3_pct": 1.7,
                    },
                ],
            }
            status, body = app.dispatch("POST", "/api/cells/batches", json.dumps(payload).encode())
            self.assertEqual(status, 200)
            self.assertEqual(body["revision"], 1)
            self.assertEqual(body["valid_count"], 2)

            st_cp, cp_body = app.dispatch("GET", "/api/cells/checkpoints?shift_batch=SHIFT-HTTP-1")
            self.assertEqual(st_cp, 200)
            self.assertEqual(cp_body["step_count"], 1)

            st_rec, rec_body = app.dispatch(
                "POST", "/api/cells/reconcile", json.dumps({"shift_batch": "SHIFT-HTTP-1"}).encode()
            )
            self.assertEqual(st_rec, 200)
            self.assertEqual(rec_body["committed_batch_count"], 1)
            self.assertEqual(len(rec_body["reconcile_digest"]), 64)
        finally:
            app.close()

    def test_http_dispatch_version_rollback_and_conflict_handling(self) -> None:
        app = FluoriteApiApp(":memory:")
        try:
            app.store.register_rule_version(
                ReagentRuleVersion("rule-v2", 430.0, 9.4, 38.0, 2.0, 0.05, 0.08),
                activate=True,
            )
            st_rb, rb_body = app.dispatch(
                "POST",
                "/api/cells/versions/rollback",
                json.dumps({"target_version_id": "rule-v1", "reason": "test_rb"}).encode(),
            )
            self.assertEqual(st_rb, 200)
            self.assertEqual(rb_body["active_version_id"], "rule-v1")

            st_missing, _ = app.dispatch(
                "POST",
                "/api/cells/versions/rollback",
                json.dumps({"target_version_id": "rule-999"}).encode(),
            )
            self.assertEqual(st_missing, 404)
        finally:
            app.close()

    def test_real_port_http_server_healthz_and_routes_smoke(self) -> None:
        app = FluoriteApiApp(":memory:")
        server = create_http_server(app, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        thread.start()
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")
                self.assertEqual(health["active_version"], "rule-v1")

            with opener.open(f"http://127.0.0.1:{port}/routes", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                routes = json.loads(resp.read().decode("utf-8"))["routes"]
                paths = {r["path"] for r in routes}
                self.assertIn("/api/cells/batches", paths)
                self.assertIn("/api/cells/checkpoints", paths)
                self.assertIn("/api/cells/versions/rollback", paths)
                self.assertIn("/api/cells/reconcile", paths)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            app.close()


if __name__ == "__main__":
    unittest.main()

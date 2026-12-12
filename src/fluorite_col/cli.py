"""Command-line interface for fluorite flotation gradient alignment."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from fluorite_col.concentrate_db import ConcentrateStoreService
from fluorite_col.http_api import FluoriteApiApp, create_http_server
from fluorite_col.ore_reconcile import OreReconcileService
from fluorite_col.pulp_sharding import PulpSample, ShiftWindowSpec


def run_demo_command(db_path: str = ":memory:") -> dict[str, object]:
    """Execute an end-to-end fluorite flotation alignment demo and return JSON diagnostics."""
    store = ConcentrateStoreService(db_path=db_path, bootstrap_default=True)
    try:
        pipeline = OreReconcileService(store)
        shift_batch = "SHIFT-20261211-A"
        start_ms = 1_700_000_000_000
        end_ms = start_ms + 3600
        window = ShiftWindowSpec(shift_batch, start_ms, end_ms)

        samples = pipeline.generate_sample_stream(
            count=36,
            shift_batch=shift_batch,
            window_start_ms=start_ms,
            include_anomalies=True,
        )
        # Add one boundary sample exactly at window_end_ms to confirm strict half-open cutoff.
        samples.append(
            PulpSample(
                sample_id="SMP-BOUNDARY-END",
                cell_no="CELL-01",
                shift_batch=shift_batch,
                ts_ms=end_ms,
                collector_gpt=420.0,
                pulp_ph=9.2,
                air_lpm=36.0,
                caf2_pct=95.5,
                sio2_pct=1.2,
                caco3_pct=1.6,
            )
        )
        pre_cp = store.get_or_init_checkpoint(shift_batch, "rule-v1")
        outcome = pipeline.process_shift_batch(
            samples=samples, window=window, batch_key="demo-batch-001"
        )
        report = pipeline.build_reconciliation_report(shift_batch, pre_checkpoint=pre_cp)
        return {
            "command": "demo",
            "shift_batch": shift_batch,
            "active_version": report.active_version_id,
            "valid_samples": outcome.sharding.valid_count,
            "out_of_window_rejected": outcome.sharding.out_of_window_count,
            "batch_drift": {
                "sio2_drift": round(outcome.drift_decision.sio2_drift, 6),
                "caco3_drift": round(outcome.drift_decision.caco3_drift, 6),
                "grad_l2": round(outcome.drift_decision.grad_l2, 6),
                "passed": outcome.drift_decision.passed,
            },
            "quarantine_count": report.quarantined_cell_count,
            "checkpoint_revision": report.post_revision,
            "reconcile_digest": report.reconcile_digest,
        }
    finally:
        store.close()


def run_bench_command(items: int, batch_size: int) -> dict[str, object]:
    """Execute the O(N) microbatch throughput and tracemalloc benchmark."""
    store = ConcentrateStoreService(":memory:", bootstrap_default=True)
    try:
        pipeline = OreReconcileService(store)
        report = pipeline.run_linear_benchmark(items=items, batch_size=batch_size)
        return {
            "command": "bench",
            "items": report.items,
            "batch_size": report.batch_size,
            "elapsed_ms": report.elapsed_ms,
            "items_per_sec": report.items_per_sec,
            "p95_latency_ms": report.p95_latency_ms,
            "peak_memory_kb": report.peak_memory_kb,
            "double_n_time_ratio": report.double_n_time_ratio,
        }
    finally:
        store.close()


def run_fault_replay_command() -> dict[str, object]:
    """Replay five-mode numerical equivalence and version-swap dirty-batch isolation."""
    store = ConcentrateStoreService(":memory:", bootstrap_default=True)
    try:
        pipeline = OreReconcileService(store)
        shift_batch = "SHIFT-FAULT-REPLAY"
        start_ms = 1_700_005_000_000
        window = ShiftWindowSpec(shift_batch, start_ms, start_ms + 10_000)
        samples = pipeline.generate_sample_stream(
            count=24, shift_batch=shift_batch, window_start_ms=start_ms, include_anomalies=True
        )
        equiv = pipeline.verify_five_mode_equivalence(samples, window, microbatch_size=5)
        swap = pipeline.replay_version_swap_isolation(samples, window)
        return {
            "command": "fault-replay",
            "five_mode_equivalence": {
                "passed": equiv.passed,
                "max_grad_delta": equiv.max_grad_delta,
                "max_weight_delta": equiv.max_weight_delta,
                "all_digests_equal": equiv.all_digests_equal,
                "valid_sample_count": equiv.valid_sample_count,
                "mode_digests": equiv.mode_digests,
            },
            "version_swap_isolation": {
                "previous_version_id": swap.previous_version_id,
                "active_version_id": swap.active_version_id,
                "evicted_buffers": list(swap.evicted_buffers),
                "stale_batch_rejected": swap.stale_batch_rejected,
                "weights_unpolluted": swap.weights_unpolluted,
            },
        }
    finally:
        store.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fluorite_col",
        description="Fluorite reverse-flotation silica/calcite microbatch gradient alignment CLI",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    demo_p = sub.add_parser("demo", help="Run full fluorite flotation alignment demo")
    demo_p.add_argument("--db-path", default=":memory:", help="SQLite database path")

    bench_p = sub.add_parser("bench", help="Run O(N) throughput and memory benchmark")
    bench_p.add_argument("--items", type=int, default=1000, help="Number of pulp samples")
    bench_p.add_argument("--batch-size", type=int, default=32, help="Microbatch size")

    sub.add_parser("fault-replay", help="Replay five-mode equivalence and version rollback guard")

    serve_p = sub.add_parser("serve", help="Start stdlib HTTP API server")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind address")
    serve_p.add_argument("--port", type=int, default=18615, help="Listen port")
    serve_p.add_argument(
        "--db-path",
        default=os.environ.get("FLUORITE_DB_PATH", ":memory:"),
        help="SQLite WAL database path",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.subcommand == "demo":
        print(json.dumps(run_demo_command(db_path=args.db_path), indent=2, sort_keys=True))
        return 0
    if args.subcommand == "bench":
        print(json.dumps(run_bench_command(args.items, args.batch_size), indent=2, sort_keys=True))
        return 0
    if args.subcommand == "fault-replay":
        print(json.dumps(run_fault_replay_command(), indent=2, sort_keys=True))
        return 0
    if args.subcommand == "serve":
        app = FluoriteApiApp(db_path=args.db_path)
        server = create_http_server(app, host=args.host, port=args.port)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            app.close()
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())

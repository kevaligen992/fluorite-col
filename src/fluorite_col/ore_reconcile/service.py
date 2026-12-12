"""End-to-end reconciliation, five-mode equivalence verifier, and O(N) benchmark."""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
import tracemalloc
from typing import Sequence

from fluorite_col.air_accumulator.contracts import StaleVersionAccumulatorError
from fluorite_col.air_accumulator.service import AirAccumulatorService
from fluorite_col.concentrate_db.contracts import (
    ConcentrateCheckpoint,
    ReagentRuleVersion,
    default_rule_version,
)
from fluorite_col.concentrate_db.service import ConcentrateStoreService
from fluorite_col.froth_reducer.service import FrothReducerService
from fluorite_col.ore_reconcile.contracts import (
    BenchmarkReport,
    FiveModeEquivalenceReport,
    PipelineBatchOutcome,
    ReconciliationReport,
    VersionSwapReplayReport,
)
from fluorite_col.pulp_sharding.contracts import PulpSample, ShiftWindowSpec
from fluorite_col.pulp_sharding.service import PulpShardingService
from fluorite_col.reagent_align.service import ReagentAlignService
from fluorite_col.silica_gate.service import SilicaGateService


class OreReconcileService:
    """Orchestrates full-pipeline batch execution, reconciliation, and fault replays."""

    def __init__(
        self,
        store: ConcentrateStoreService,
        sharding: PulpShardingService | None = None,
        aligner: ReagentAlignService | None = None,
        reducer: FrothReducerService | None = None,
        accumulator: AirAccumulatorService | None = None,
        gate: SilicaGateService | None = None,
    ) -> None:
        self._store = store
        self._sharding = sharding or PulpShardingService()
        self._aligner = aligner or ReagentAlignService()
        self._reducer = reducer or FrothReducerService()
        self._accumulator = accumulator or AirAccumulatorService(store, self._reducer)
        self._gate = gate or SilicaGateService(store, self._accumulator)

    @property
    def store(self) -> ConcentrateStoreService:
        return self._store

    @property
    def accumulator(self) -> AirAccumulatorService:
        return self._accumulator

    @property
    def gate(self) -> SilicaGateService:
        return self._gate

    def generate_sample_stream(
        self,
        count: int,
        shift_batch: str = "SHIFT-20261211-A",
        window_start_ms: int = 1_700_000_000_000,
        include_anomalies: bool = True,
    ) -> list[PulpSample]:
        """Generate deterministic fluorite reverse-flotation telemetry across 6 cells."""
        rng = random.Random(20261716 + count)
        cells = ("CELL-01", "CELL-02", "CELL-03", "CELL-04", "CELL-05", "CELL-06")
        samples: list[PulpSample] = []
        for idx in range(count):
            cell_no = cells[idx % len(cells)]
            collector = 420.0 + rng.uniform(-35.0, 35.0)
            pulp_ph = 9.2 + rng.uniform(-0.45, 0.45)
            air_lpm = 36.0 + rng.uniform(-5.5, 5.5)
            caf2 = 95.4 + rng.uniform(-1.6, 1.4)
            sio2 = max(0.2, 1.35 - 0.004 * (collector - 420.0) + rng.uniform(-0.25, 0.25))
            caco3 = max(0.2, 1.85 - 0.15 * (pulp_ph - 9.2) + rng.uniform(-0.25, 0.25))
            tube_blocked = False
            if include_anomalies and idx == count - 3 and count >= 12:
                collector, tube_blocked = -999.0, True
            elif include_anomalies and cell_no == "CELL-06" and idx < 18:
                sio2, caco3 = 8.9, 7.8
            samples.append(
                PulpSample(
                    f"SMP-{idx:05d}", cell_no, shift_batch, window_start_ms + idx * 100,
                    round(collector, 4), round(pulp_ph, 4), round(air_lpm, 4),
                    round(caf2, 4), round(sio2, 4), round(caco3, 4), False, tube_blocked,
                )
            )
        return samples

    def process_shift_batch(
        self,
        samples: Sequence[PulpSample],
        window: ShiftWindowSpec,
        batch_key: str,
        expected_revision: int | None = None,
        enable_slime_gate: bool = True,
    ) -> PipelineBatchOutcome:
        """Run sharding, slime cell gating, alignment, reduction, and checkpoint commit."""
        rule = self._store.get_active_rule_version()
        if rule is None:
            raise ValueError("No active reagent rule version registered")
        prior_cp = self._store.get_or_init_checkpoint(window.shift_batch, rule.version_id)
        sharding_report = self._sharding.ingest_shift_stream(samples, window)
        ref_stats = self._aligner.reference_stats_for_rule(rule)

        cell_weights: dict[str, float] = {}
        cell_scores = ()
        if enable_slime_gate and sharding_report.shards:
            cell_residuals: dict[str, tuple[float, float]] = {}
            for shard in sharding_report.shards:
                fin = self._reducer.finalize(
                    self._reducer.reduce_batch(self._aligner.align_shard(shard, rule, stats=ref_stats), prior_cp.weights)
                )
                if fin.valid_count > 0:
                    cell_residuals[shard.cell_no] = (fin.mean_sio2_residual, fin.mean_caco3_residual)
            cell_weights, cell_scores = self._gate.assess_and_quarantine_cells(
                window.shift_batch, rule.version_id, cell_residuals
            )

        partials = [
            self._reducer.reduce_batch(
                self._aligner.align_shard(shard, rule, stats=ref_stats, cell_weights=cell_weights or None),
                prior_cp.weights,
            )
            for shard in sharding_report.shards
        ]
        merged = (
            self._reducer.merge_partials(partials)
            if partials
            else self._reducer.create_identity(window.shift_batch, rule.version_id)
        )
        drift_decision = self._gate.evaluate_batch_drift(self._reducer.finalize(merged), prior_cp)
        commit_out = self._accumulator.apply_partial_direct(
            merged, batch_key=batch_key, expected_revision=expected_revision
        )
        return PipelineBatchOutcome(
            window.shift_batch, rule.version_id, batch_key, sharding_report, cell_scores, drift_decision, commit_out
        )

    def build_reconciliation_report(
        self, shift_batch: str, pre_checkpoint: ConcentrateCheckpoint | None = None
    ) -> ReconciliationReport:
        """Build a deterministic pre/post checkpoint reconciliation digest."""
        active = self._store.get_active_rule_version()
        active_id = active.version_id if active is not None else "none"
        post_cp = self._store.get_checkpoint(shift_batch)
        batches = self._store.list_committed_batches(shift_batch)
        quarantines = self._store.list_quarantined_cells(shift_batch)
        pre_rev, pre_step = (pre_checkpoint.revision, pre_checkpoint.step_count) if pre_checkpoint else (0, 0)
        post_rev, post_step = (post_cp.revision, post_cp.step_count) if post_cp else (0, 0)
        res_sio2, res_caco3 = (post_cp.residual_sio2, post_cp.residual_caco3) if post_cp else (0.0, 0.0)
        cp_digest = post_cp.digest if post_cp else ""
        retracted_cnt = sum(1 for b in batches if b.retracted)

        payload = {
            "shift_batch": shift_batch, "active_version_id": active_id, "pre_revision": pre_rev,
            "post_revision": post_rev, "post_step_count": post_step, "committed": len(batches),
            "retracted": retracted_cnt, "quarantined": len(quarantines), "checkpoint_digest": cp_digest,
        }
        rec_digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return ReconciliationReport(
            shift_batch, active_id, pre_rev, post_rev, pre_step, post_step, len(batches),
            retracted_cnt, len(quarantines), res_sio2, res_caco3, cp_digest, rec_digest,
        )

    def _run_mode_isolated(
        self, sample_groups: Sequence[Sequence[PulpSample]], shift_batch: str, rule: ReagentRuleVersion
    ) -> tuple[tuple[float, ...], tuple[float, ...], str, int]:
        tmp_store = ConcentrateStoreService(":memory:", bootstrap_default=False)
        tmp_store.register_rule_version(rule, activate=True)
        cp = tmp_store.get_or_init_checkpoint(shift_batch, rule.version_id)
        acc = AirAccumulatorService(tmp_store, self._reducer)
        stats = self._aligner.reference_stats_for_rule(rule)
        for group in sample_groups:
            aligned = self._aligner.align_samples(group, shift_batch, rule, stats=stats)
            acc.stage_partial(self._reducer.reduce_batch(aligned, cp.weights))
        out = acc.flush_and_commit(shift_batch, batch_key="equiv-check-step")
        tmp_store.close()
        return out.reduction.mean_grad, out.checkpoint.weights, out.reduction.reduction_digest, out.reduction.valid_count

    def verify_five_mode_equivalence(
        self, samples: Sequence[PulpSample], window: ShiftWindowSpec, microbatch_size: int = 5
    ) -> FiveModeEquivalenceReport:
        """Verify bit-exact equivalence across single, microbatch, full, shuffled, and padded shards."""
        rule = self._store.get_active_rule_version() or default_rule_version("rule-v1")
        sharded = self._sharding.ingest_shift_stream(samples, window)
        flat = [s for shard in sharded.shards for s in shard.samples]
        shuffled = list(flat)
        random.Random(171605).shuffle(shuffled)
        micro_slices = self._sharding.slice_microbatches(flat, window, batch_size=microbatch_size, pad_tail=False)
        padded_slices = self._sharding.slice_microbatches(shuffled, window, batch_size=microbatch_size + 2, pad_tail=True)
        extra_pad = self._sharding.create_padding_slot(window.shift_batch, "CELL-01", 9999, window.window_start_ms)

        modes = {
            "single": [[s] for s in flat],
            "microbatch": [sl.samples for sl in micro_slices],
            "full_batch": [flat],
            "shuffled": [shuffled],
            "padded_sharded": [tuple(sl.samples) + (extra_pad,) for sl in padded_slices],
        }
        results = {name: self._run_mode_isolated(groups, window.shift_batch, rule) for name, groups in modes.items()}
        base_grad, base_w, base_digest, base_cnt = results["full_batch"]
        max_g = max(abs(a - b) for g, _, _, _ in results.values() for a, b in zip(base_grad, g))
        max_w = max(abs(a - b) for _, w, _, _ in results.values() for a, b in zip(base_w, w))
        digests = {name: d for name, (_, _, d, _) in results.items()}
        all_equal = all(d == base_digest for d in digests.values())
        return FiveModeEquivalenceReport(
            all_equal and max_g <= 1e-12 and max_w <= 1e-12, max_g, max_w, all_equal, digests, base_cnt
        )

    def replay_version_swap_isolation(
        self, samples: Sequence[PulpSample], window: ShiftWindowSpec
    ) -> VersionSwapReplayReport:
        """Prove rule rollback evicts in-flight buffers and rejects stale-version batches."""
        tmp_store = ConcentrateStoreService(":memory:", bootstrap_default=True)
        v2 = ReagentRuleVersion("rule-v2", 435.0, 9.4, 38.0, 2.0, 0.08, 0.06)
        tmp_store.register_rule_version(v2, activate=True)
        acc = AirAccumulatorService(tmp_store, self._reducer)
        gate = SilicaGateService(tmp_store, acc)
        cp_v2 = tmp_store.get_or_init_checkpoint(window.shift_batch, "rule-v2")
        partial_v2 = self._reducer.reduce_batch(
            self._aligner.align_samples(samples[:8], window.shift_batch, v2), cp_v2.weights
        )
        acc.stage_partial(partial_v2)
        rb = gate.guarded_rollback_version("rule-v1", reason="fault_replay_version_swap")
        cp_before = tmp_store.get_or_init_checkpoint(window.shift_batch, "rule-v1")
        rejected = False
        try:
            acc.stage_partial(partial_v2)
        except StaleVersionAccumulatorError:
            rejected = True
        cp_after = tmp_store.get_checkpoint(window.shift_batch)
        unpolluted = cp_after is not None and cp_after.weights == cp_before.weights and cp_after.version_id == "rule-v1"
        tmp_store.close()
        return VersionSwapReplayReport(
            rb.rollback.previous_version_id, rb.rollback.active_version_id, rb.evicted_buffers, rejected, unpolluted
        )

    def _run_bench_pass(self, count: int, batch_size: int) -> tuple[float, list[float]]:
        shift, start_ms = f"BENCH-{count}", 1_700_100_000_000
        window = ShiftWindowSpec(shift, start_ms, start_ms + count * 100 + 1000)
        rule = default_rule_version("rule-bench")
        stats = self._aligner.reference_stats_for_rule(rule)
        samples = self.generate_sample_stream(count, shift, start_ms, include_anomalies=False)
        slices = self._sharding.slice_microbatches(samples, window, batch_size=batch_size)
        weights = tuple(0.0 for _ in range(8))
        latencies_ms: list[float] = []
        t0 = time.perf_counter()
        acc_partial = self._reducer.create_identity(shift, rule.version_id)
        for sl in slices:
            s0 = time.perf_counter()
            part = self._reducer.reduce_batch(self._aligner.align_microbatch(sl, rule, stats=stats), weights)
            acc_partial = self._reducer.merge_partials((acc_partial, part))
            latencies_ms.append((time.perf_counter() - s0) * 1000.0)
        self._reducer.finalize(acc_partial)
        return (time.perf_counter() - t0) * 1000.0, latencies_ms

    def run_linear_benchmark(self, items: int = 1000, batch_size: int = 32) -> BenchmarkReport:
        """Measure O(N) microbatch throughput, P95 latency, and tracemalloc peak KB."""
        elapsed_ms, latencies = self._run_bench_pass(items, batch_size)
        double_ms, _ = self._run_bench_pass(items * 2, batch_size)
        tracemalloc.start()
        try:
            self._run_bench_pass(items, batch_size)
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        sorted_lat = sorted(latencies)
        p95_idx = min(len(sorted_lat) - 1, int(math.ceil(0.95 * len(sorted_lat))) - 1) if sorted_lat else 0
        p95_ms = sorted_lat[p95_idx] if sorted_lat else 0.0
        ips = (items / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0
        ratio = (double_ms / elapsed_ms) if elapsed_ms > 0 else 0.0
        return BenchmarkReport(
            items, batch_size, round(elapsed_ms, 3), round(ips, 2),
            round(p95_ms, 4), round(peak_bytes / 1024.0, 2), round(ratio, 3),
        )

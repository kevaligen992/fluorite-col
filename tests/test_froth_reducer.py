"""Unit tests for froth_reducer deterministic fixed-scale cross-shard reduction."""

from __future__ import annotations

import random
import unittest

from fluorite_col.concentrate_db import ZERO_WEIGHTS, default_rule_version
from fluorite_col.froth_reducer import FrothReducerService, ReductionVersionMismatchError
from fluorite_col.pulp_sharding import PulpSample
from fluorite_col.reagent_align import ReagentAlignService


def _build_samples(count: int) -> list[PulpSample]:
    rng = random.Random(171603)
    out: list[PulpSample] = []
    for idx in range(count):
        out.append(
            PulpSample(
                sample_id=f"SMP-{idx:03d}",
                cell_no=f"CELL-{(idx % 4) + 1:02d}",
                shift_batch="SHIFT-A",
                ts_ms=1000 + idx * 50,
                collector_gpt=420.0 + rng.uniform(-30.0, 30.0),
                pulp_ph=9.2 + rng.uniform(-0.3, 0.3),
                air_lpm=36.0 + rng.uniform(-4.0, 4.0),
                caf2_pct=95.0 + rng.uniform(-1.5, 1.5),
                sio2_pct=1.4 + rng.uniform(-0.4, 0.4),
                caco3_pct=1.9 + rng.uniform(-0.4, 0.4),
            )
        )
    return out


class TestFrothReducer(unittest.TestCase):
    def setUp(self) -> None:
        self.rule = default_rule_version("rule-v1")
        self.aligner = ReagentAlignService()
        self.reducer = FrothReducerService()
        self.weights = (0.12, -0.05, 0.08, -0.03, -0.07, 0.11, -0.04, 0.06)

    def test_single_vs_microbatch_vs_full_batch_bit_exact(self) -> None:
        samples = _build_samples(19)
        stats = self.aligner.reference_stats_for_rule(self.rule)

        full_fin = self.reducer.finalize(
            self.reducer.reduce_batch(
                self.aligner.align_samples(samples, "SHIFT-A", self.rule, stats=stats),
                self.weights,
            )
        )
        single_batches = [
            self.aligner.align_samples([s], "SHIFT-A", self.rule, stats=stats) for s in samples
        ]
        single_fin = self.reducer.reduce_many_and_finalize(
            single_batches, self.weights, "SHIFT-A", self.rule.version_id
        )
        micro_batches = [
            self.aligner.align_samples(samples[i : i + 4], "SHIFT-A", self.rule, stats=stats)
            for i in range(0, len(samples), 4)
        ]
        micro_fin = self.reducer.reduce_many_and_finalize(
            micro_batches, self.weights, "SHIFT-A", self.rule.version_id
        )

        self.assertEqual(full_fin.mean_grad, single_fin.mean_grad)
        self.assertEqual(full_fin.mean_grad, micro_fin.mean_grad)
        self.assertEqual(full_fin.mean_loss, micro_fin.mean_loss)
        self.assertEqual(full_fin.reduction_digest, single_fin.reduction_digest)
        self.assertEqual(full_fin.reduction_digest, micro_fin.reduction_digest)

    def test_shuffled_order_matches_canonical_reduction(self) -> None:
        samples = _build_samples(25)
        shuffled = list(samples)
        random.Random(9988).shuffle(shuffled)
        stats = self.aligner.reference_stats_for_rule(self.rule)

        base = self.reducer.finalize(
            self.reducer.reduce_batch(
                self.aligner.align_samples(samples, "SHIFT-A", self.rule, stats=stats),
                self.weights,
            )
        )
        shuf = self.reducer.finalize(
            self.reducer.reduce_batch(
                self.aligner.align_samples(shuffled, "SHIFT-A", self.rule, stats=stats),
                self.weights,
            )
        )
        self.assertEqual(base.mean_grad, shuf.mean_grad)
        self.assertEqual(base.reduction_digest, shuf.reduction_digest)

    def test_unequal_cell_shards_avoid_average_of_averages_bias(self) -> None:
        # 1 sample in shard A vs 9 identical samples in shard B
        sample_a = PulpSample("S-A", "CELL-01", "SHIFT-A", 1000, 470.0, 9.2, 36.0, 95.0, 4.0, 2.0)
        samples_b = [
            PulpSample(f"S-B-{i}", "CELL-02", "SHIFT-A", 1100 + i, 370.0, 9.2, 36.0, 95.0, 1.0, 1.0)
            for i in range(9)
        ]
        stats = self.aligner.reference_stats_for_rule(self.rule)
        shard_a = self.aligner.align_samples([sample_a], "SHIFT-A", self.rule, stats=stats)
        shard_b = self.aligner.align_samples(samples_b, "SHIFT-A", self.rule, stats=stats)
        combined = self.aligner.align_samples([sample_a, *samples_b], "SHIFT-A", self.rule, stats=stats)

        merged_fin = self.reducer.reduce_many_and_finalize(
            [shard_a, shard_b], ZERO_WEIGHTS, "SHIFT-A", self.rule.version_id
        )
        direct_fin = self.reducer.finalize(self.reducer.reduce_batch(combined, ZERO_WEIGHTS))
        self.assertEqual(merged_fin.mean_grad, direct_fin.mean_grad)
        # Expected global mean sio2 residual is (4.0 + 9*1.0)/10 = 1.3 (NOT (4.0 + 1.0)/2 = 2.5)
        self.assertAlmostEqual(merged_fin.mean_sio2_residual, 1.3, places=10)

    def test_padding_and_blocked_rows_zero_contribution_to_reduction(self) -> None:
        clean = _build_samples(8)
        dirty = list(clean) + [
            PulpSample("PAD-1", "CELL-01", "SHIFT-A", 2000, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, is_padding=True),
            PulpSample("BLK-1", "CELL-02", "SHIFT-A", 2001, -999.0, 9.2, 36.0, 95.0, 9.0, 9.0, tube_blocked=True),
        ]
        stats = self.aligner.reference_stats_for_rule(self.rule)
        fin_clean = self.reducer.finalize(
            self.reducer.reduce_batch(
                self.aligner.align_samples(clean, "SHIFT-A", self.rule, stats=stats),
                self.weights,
            )
        )
        fin_dirty = self.reducer.finalize(
            self.reducer.reduce_batch(
                self.aligner.align_samples(dirty, "SHIFT-A", self.rule, stats=stats),
                self.weights,
            )
        )
        self.assertEqual(fin_clean.mean_grad, fin_dirty.mean_grad)
        self.assertEqual(fin_clean.reduction_digest, fin_dirty.reduction_digest)
        self.assertEqual(fin_dirty.valid_count, 8)
        self.assertEqual(fin_dirty.masked_count, 2)

    def test_merging_mismatched_versions_raises(self) -> None:
        p1 = self.reducer.create_identity("SHIFT-A", "rule-v1")
        p2 = self.reducer.create_identity("SHIFT-A", "rule-v2")
        with self.assertRaises(ReductionVersionMismatchError):
            self.reducer.merge_partials((p1, p2))

    def test_all_masked_batch_finalizes_to_zero_grad_and_zero_count(self) -> None:
        pad = PulpSample("PAD-0", "CELL-01", "SHIFT-A", 1000, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, is_padding=True)
        aligned = self.aligner.align_samples([pad], "SHIFT-A", self.rule)
        fin = self.reducer.finalize(self.reducer.reduce_batch(aligned, self.weights))
        self.assertEqual(fin.valid_count, 0)
        self.assertEqual(fin.mean_grad, ZERO_WEIGHTS)
        self.assertEqual(fin.mean_loss, 0.0)


if __name__ == "__main__":
    unittest.main()

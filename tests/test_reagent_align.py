"""Unit tests for reagent_align cancellation-safe scaling and sentinel isolation."""

from __future__ import annotations

import math
import unittest

from fluorite_col.concentrate_db import default_rule_version
from fluorite_col.pulp_sharding import PulpSample
from fluorite_col.reagent_align import ReagentAlignService, SentinelRuleSpec


def _make_sample(
    sample_id: str,
    collector_gpt: float = 420.0,
    pulp_ph: float = 9.2,
    air_lpm: float = 36.0,
    caf2_pct: float = 95.0,
    sio2_pct: float = 1.3,
    caco3_pct: float = 1.8,
    is_padding: bool = False,
    tube_blocked: bool = False,
) -> PulpSample:
    return PulpSample(
        sample_id=sample_id,
        cell_no="CELL-01",
        shift_batch="SHIFT-A",
        ts_ms=1000,
        collector_gpt=collector_gpt,
        pulp_ph=pulp_ph,
        air_lpm=air_lpm,
        caf2_pct=caf2_pct,
        sio2_pct=sio2_pct,
        caco3_pct=caco3_pct,
        is_padding=is_padding,
        tube_blocked=tube_blocked,
    )


class TestReagentAlign(unittest.TestCase):
    def setUp(self) -> None:
        self.rule = default_rule_version("rule-v1")
        self.svc = ReagentAlignService()

    def test_sentinel_readings_isolated_from_stats_and_zeroed(self) -> None:
        samples = [
            _make_sample("S-1", collector_gpt=410.0),
            _make_sample("S-2", collector_gpt=430.0),
            _make_sample("S-SENT-LOW", collector_gpt=-999.0),
            _make_sample("S-SENT-HIGH", air_lpm=9999.0),
            _make_sample("S-PH-BAD", pulp_ph=16.5),
            _make_sample("S-BLOCK", tube_blocked=True),
        ]
        stats = self.svc.fit_calibration_stats(samples, self.rule)
        self.assertEqual(stats.valid_count, 2)
        self.assertEqual(stats.sentinel_count, 4)
        self.assertAlmostEqual(stats.means[0], 420.0, places=9)

        aligned = self.svc.align_samples(samples, "SHIFT-A", self.rule, stats=stats)
        self.assertEqual(aligned.valid_count, 2)
        self.assertEqual(aligned.sentinel_count, 4)
        for row in aligned.rows[2:]:
            self.assertFalse(row.is_valid)
            self.assertTrue(row.sentinel_isolated)
            self.assertEqual(row.features, (0.0, 0.0, 0.0, 0.0))
            self.assertEqual(row.row_weight, 0.0)

    def test_shifted_anchor_variance_avoids_catastrophic_cancellation(self) -> None:
        wide_svc = ReagentAlignService(SentinelRuleSpec(sentinel_high=1e12))
        base = 1e8
        samples = [
            _make_sample("S-1", collector_gpt=base + 1.0),
            _make_sample("S-2", collector_gpt=base + 2.0),
            _make_sample("S-3", collector_gpt=base + 3.0),
        ]
        stats = wide_svc.fit_calibration_stats(samples, self.rule)
        expected_var = 2.0 / 3.0
        self.assertAlmostEqual(stats.variances[0], expected_var, places=10)
        self.assertAlmostEqual(stats.means[0], base + 2.0, places=8)

    def test_zero_variance_column_resolves_to_zero_without_nan(self) -> None:
        samples = [
            _make_sample("S-1", collector_gpt=400.0, pulp_ph=9.2),
            _make_sample("S-2", collector_gpt=440.0, pulp_ph=9.2),
        ]
        stats = self.svc.fit_calibration_stats(samples, self.rule)
        self.assertTrue(stats.zero_var_mask[1])
        self.assertEqual(stats.stds[1], 0.0)

        aligned = self.svc.align_samples(samples, "SHIFT-A", self.rule, stats=stats)
        for row in aligned.rows:
            self.assertTrue(all(math.isfinite(x) for x in row.features))
            self.assertEqual(row.features[1], 0.0)

    def test_padding_rows_emit_strict_zero_features_and_weight(self) -> None:
        pad = _make_sample("PAD-1", collector_gpt=500.0, is_padding=True)
        aligned = self.svc.align_samples([pad], "SHIFT-A", self.rule)
        self.assertEqual(aligned.valid_count, 0)
        self.assertEqual(aligned.masked_count, 1)
        self.assertEqual(aligned.sentinel_count, 0)
        self.assertEqual(aligned.rows[0].features, (0.0, 0.0, 0.0, 0.0))
        self.assertEqual(aligned.rows[0].row_weight, 0.0)

    def test_extreme_aeration_clamped_within_bounds(self) -> None:
        surge = _make_sample("S-SURGE", air_lpm=2500.0)
        aligned = self.svc.align_samples([surge], "SHIFT-A", self.rule)
        self.assertEqual(aligned.rows[0].features[2], self.svc.spec.feature_clamp)

    def test_mismatched_scale_stats_version_rejected(self) -> None:
        other_rule = default_rule_version("rule-v2")
        stats_v1 = self.svc.reference_stats_for_rule(self.rule)
        with self.assertRaises(ValueError):
            self.svc.align_samples([_make_sample("S-1")], "SHIFT-A", other_rule, stats=stats_v1)


if __name__ == "__main__":
    unittest.main()

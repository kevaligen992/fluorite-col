"""Unit tests for pulp_sharding windowing, masking, and cell sharding."""

from __future__ import annotations

import math
import unittest

from fluorite_col.pulp_sharding import (
    PulpSample,
    PulpShardingService,
    ShiftWindowSpec,
    WindowBoundaryError,
)


def _sample(
    sample_id: str,
    cell_no: str = "CELL-01",
    shift_batch: str = "SHIFT-A",
    ts_ms: int = 1000,
    collector_gpt: float = 420.0,
    is_padding: bool = False,
    tube_blocked: bool = False,
) -> PulpSample:
    return PulpSample(
        sample_id=sample_id,
        cell_no=cell_no,
        shift_batch=shift_batch,
        ts_ms=ts_ms,
        collector_gpt=collector_gpt,
        pulp_ph=9.2,
        air_lpm=36.0,
        caf2_pct=95.5,
        sio2_pct=1.2,
        caco3_pct=1.7,
        is_padding=is_padding,
        tube_blocked=tube_blocked,
    )


class TestPulpSharding(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = PulpShardingService()
        self.window = ShiftWindowSpec("SHIFT-A", window_start_ms=1000, window_end_ms=2000)

    def test_half_open_window_excludes_exact_end_boundary(self) -> None:
        samples = [
            _sample("S-EARLY", ts_ms=999),
            _sample("S-START", ts_ms=1000),
            _sample("S-MID", ts_ms=1500),
            _sample("S-END", ts_ms=2000),
            _sample("S-OTHER-SHIFT", shift_batch="SHIFT-B", ts_ms=1200),
        ]
        report = self.svc.ingest_shift_stream(samples, self.window)
        self.assertEqual(report.accepted_count, 2)
        self.assertEqual(report.valid_count, 2)
        self.assertEqual(report.out_of_window_count, 3)
        self.assertEqual(report.rejected_sample_ids, ("S-EARLY", "S-END", "S-OTHER-SHIFT"))

    def test_malformed_shift_window_raises(self) -> None:
        with self.assertRaises(WindowBoundaryError):
            ShiftWindowSpec("SHIFT-A", window_start_ms=2000, window_end_ms=2000)
        with self.assertRaises(WindowBoundaryError):
            ShiftWindowSpec("SHIFT-A", window_start_ms=3000, window_end_ms=2000)

    def test_blocked_tube_and_nonfinite_masked_out(self) -> None:
        samples = [
            _sample("S-OK", ts_ms=1100),
            _sample("S-BLOCKED", ts_ms=1200, tube_blocked=True),
            _sample("S-NAN", ts_ms=1300, collector_gpt=math.nan),
            _sample("S-INF", ts_ms=1400, collector_gpt=math.inf),
        ]
        report = self.svc.ingest_shift_stream(samples, self.window)
        self.assertEqual(report.accepted_count, 4)
        self.assertEqual(report.valid_count, 1)
        self.assertEqual(report.blocked_count, 1)
        self.assertEqual(report.shards[0].valid_mask, (False, False, False, True))

    def test_padding_slots_masked_without_counting_as_valid(self) -> None:
        pad = self.svc.create_padding_slot("SHIFT-A", "CELL-01", 1, 1000)
        report = self.svc.ingest_shift_stream([_sample("S-1", ts_ms=1100), pad], self.window)
        self.assertEqual(report.valid_count, 1)
        self.assertEqual(report.padding_count, 1)
        self.assertFalse(self.svc.is_valid_slot(pad))

    def test_cell_sharding_orders_canonically_across_cells(self) -> None:
        samples = [
            _sample("S-02", cell_no="CELL-02", ts_ms=1300),
            _sample("S-01", cell_no="CELL-01", ts_ms=1200),
            _sample("S-00", cell_no="CELL-02", ts_ms=1100),
        ]
        report = self.svc.ingest_shift_stream(samples, self.window)
        self.assertEqual([s.cell_no for s in report.shards], ["CELL-01", "CELL-02"])
        self.assertEqual([x.sample_id for x in report.shards[1].samples], ["S-00", "S-02"])

    def test_microbatch_slicing_with_tail_padding(self) -> None:
        samples = [_sample(f"S-{i:02d}", ts_ms=1000 + i * 10) for i in range(5)]
        slices = self.svc.slice_microbatches(
            samples, self.window, batch_size=3, pad_tail=True, canonical_sort=True
        )
        self.assertEqual(len(slices), 2)
        self.assertEqual(slices[0].valid_count, 3)
        self.assertEqual(slices[0].padded_slots, 0)
        self.assertEqual(len(slices[1].samples), 3)
        self.assertEqual(slices[1].valid_count, 2)
        self.assertEqual(slices[1].padded_slots, 1)
        self.assertEqual(slices[1].valid_mask, (True, True, False))


if __name__ == "__main__":
    unittest.main()

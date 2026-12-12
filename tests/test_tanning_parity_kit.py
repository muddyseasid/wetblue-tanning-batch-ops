"""Unit tests for tanning_parity_kit verification and benchmark module."""

from __future__ import annotations

import unittest

from wetblue_tanning_batch.tanning_parity_kit import (
    TanningParityHarness,
    generate_tanning_dataset,
    inject_faulty_and_padded_frames,
)


class TestTanningParityKit(unittest.TestCase):
    """Tests six-mode exact parity, shift invariance, fault replay, and benchmarks."""

    def test_six_mode_exact_parity(self) -> None:
        harness = TanningParityHarness()
        report = harness.run_six_mode_parity(item_count=16, seed=1508, micro_batch_size=3)
        self.assertTrue(report.all_modes_match)
        self.assertEqual(report.max_abs_diff, "0.0000000000")
        self.assertEqual(len(report.modes), 6)
        mode_names = {item.mode for item in report.modes}
        self.assertEqual(mode_names, {"single", "micro", "full", "shuffled", "sharded", "padded"})

    def test_six_mode_parity_under_large_constant_offset(self) -> None:
        harness = TanningParityHarness()
        base = harness.run_six_mode_parity(item_count=12, seed=77, channel_offset=0.0)
        shifted = harness.run_six_mode_parity(item_count=12, seed=77, channel_offset=1e9)
        self.assertTrue(base.all_modes_match)
        self.assertTrue(shifted.all_modes_match)
        self.assertEqual(base.modes[0].weights, shifted.modes[0].weights)
        self.assertEqual(base.modes[0].bias, shifted.modes[0].bias)

    def test_fault_replay_rollback_fencing_and_wipe(self) -> None:
        harness = TanningParityHarness()
        report = harness.run_fault_replay(items=12, seed=1508)
        self.assertTrue(report.all_checks_passed)
        self.assertTrue(report.six_mode_parity_ok)
        self.assertTrue(report.offset_shift_invariant)
        self.assertTrue(report.idempotent_replay_ok)
        self.assertTrue(report.conflict_rejected)
        self.assertTrue(report.late_withdrawal_exact)
        self.assertTrue(report.rollback_fenced_stale_writer)
        self.assertTrue(report.rollback_wiped_staged_gradients)
        self.assertEqual(report.wiped_staged_microbatches, 1)

    def test_benchmark_reports_positive_throughput_and_bounded_memory(self) -> None:
        harness = TanningParityHarness()
        metrics = harness.run_benchmark(items=40, batches=4, seed=1508)
        self.assertEqual(metrics.items, 40)
        self.assertEqual(metrics.batches, 4)
        self.assertGreater(metrics.throughput_items_per_sec, 0.0)
        self.assertGreaterEqual(metrics.p95_batch_latency_ms, 0.0)
        self.assertGreater(metrics.peak_memory_kib, 0.0)
        self.assertLess(metrics.peak_memory_kib, 4096.0)

    def test_dataset_generator_is_deterministic(self) -> None:
        first = generate_tanning_dataset(count=10, seed=99)
        second = generate_tanning_dataset(count=10, seed=99)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 10)

    def test_faulty_and_padded_frame_injector_adds_noise_records(self) -> None:
        base = generate_tanning_dataset(count=12, seed=1508, cutoff_ts=1000)
        noisy = inject_faulty_and_padded_frames(base, cutoff_ts=1000)
        self.assertGreater(len(noisy), len(base))
        self.assertTrue(any(r.is_padded for r in noisy))
        self.assertTrue(any(r.stage_ts > 1000 for r in noisy))

    def test_parity_report_json_serialization(self) -> None:
        harness = TanningParityHarness()
        payload = harness.run_six_mode_parity(item_count=12, seed=55).to_dict()
        self.assertTrue(payload["all_modes_match"])
        self.assertEqual(payload["max_abs_diff"], "0.0000000000")
        self.assertEqual(len(payload["modes"]), 6)


if __name__ == "__main__":
    unittest.main()

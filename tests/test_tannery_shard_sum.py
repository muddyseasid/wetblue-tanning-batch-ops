"""Unit tests for tannery_shard_sum module."""

from __future__ import annotations

import random
import unittest
from decimal import Decimal
from fractions import Fraction

from wetblue_tanning_batch.chrome_shrink_scale import ChromeShrinkScaler
from wetblue_tanning_batch.drum_hide_ingest import (
    DrumHideIngestor,
    IngestPolicy,
    RawDrumTelemetry,
)
from wetblue_tanning_batch.tannery_shard_sum import (
    ReducerError,
    ShardExactSummary,
    TanneryShardReducer,
    quantize_fraction,
)


def _normalized_records(count: int = 12) -> tuple:
    raw = [
        RawDrumTelemetry(
            tannery_drum=f"DRUM-0{(i % 3) + 1}",
            hide_bundle=f"LOT-{(i // 3) + 1:02d}",
            sample_seq=i,
            stage_ts=400 + i,
            bath_ph=3.1 + (i % 5) * 0.12,
            cr2o3_offer_pct=1.85 + (i % 4) * 0.11,
            float_ratio=0.8 + (i % 3) * 0.09,
            drum_rpm=10.5 + (i % 4) * 0.6,
            liquor_temp_c=33.0 + (i % 6) * 0.8,
            shrink_temp_c=99.8 + (i % 5) * 0.45,
        )
        for i in range(count)
    ]
    samples = DrumHideIngestor(IngestPolicy(shard_count=4)).ingest_batch(raw).samples
    return ChromeShrinkScaler(generation_id=1).fit_and_transform(samples).records


class TestTanneryShardSum(unittest.TestCase):
    """Tests exact rational reduction, shard merging, quantization, and retraction."""

    def test_exact_order_and_shard_merge_invariance(self) -> None:
        records = _normalized_records(12)
        reducer = TanneryShardReducer(generation_id=1)

        full_summary = reducer.reduce_records(records)
        shuffled = list(records)
        random.Random(42).shuffle(shuffled)
        shuffled_summary = reducer.reduce_records(shuffled)

        single_summaries = [reducer.reduce_records([r]) for r in shuffled]
        merged_single = reducer.merge_summaries(single_summaries)

        by_shard: dict[int, list] = {}
        for rec in records:
            by_shard.setdefault(rec.shard_id, []).append(rec)
        shard_summaries = [reducer.reduce_records(items) for items in by_shard.values()]
        merged_shards = reducer.merge_summaries(shard_summaries)

        self.assertEqual(full_summary.total, shuffled_summary.total)
        self.assertEqual(full_summary.total, merged_single.total)
        self.assertEqual(full_summary.total, merged_shards.total)
        self.assertEqual(
            reducer.quantized_readout(full_summary),
            reducer.quantized_readout(merged_shards),
        )

    def test_late_drum_withdrawal_exact_retraction_and_double_guard(self) -> None:
        records = _normalized_records(12)
        reducer = TanneryShardReducer(generation_id=1)

        sum_a = reducer.accumulate_batch("b-alpha", records[:7], generation_id=1)
        readout_only_a = reducer.quantized_readout(sum_a)
        reducer.accumulate_batch("b-beta", records[7:], generation_id=1)
        self.assertEqual(reducer.current_summary().total.count, 12)

        delta = reducer.retract_batch("b-beta", reason="overheated_liquor")
        self.assertEqual(delta.retracted_summary.total.count, 5)
        self.assertEqual(reducer.current_summary().total, sum_a.total)
        self.assertEqual(reducer.quantized_readout(), readout_only_a)

        with self.assertRaises(ReducerError):
            reducer.retract_batch("b-beta")

    def test_duplicate_and_stale_generation_rejected(self) -> None:
        records = _normalized_records(6)
        reducer = TanneryShardReducer(generation_id=2)
        with self.assertRaises(ReducerError):
            reducer.accumulate_batch("b-stale", records, generation_id=1)

        reducer.accumulate_batch("b-ok", records[:3], generation_id=2)
        with self.assertRaises(ReducerError):
            reducer.accumulate_batch("b-ok", records[3:], generation_id=2)

    def test_empty_summary_quantized_readout_safe(self) -> None:
        reducer = TanneryShardReducer(generation_id=1)
        readout = reducer.quantized_readout()
        self.assertEqual(readout["count"], 0)
        self.assertEqual(readout["shrink_temp_mean"], "0.0000000000")
        self.assertEqual(readout["channels"]["bath_ph"]["variance"], "0.0000000000")

    def test_summary_serialization_roundtrip_exact(self) -> None:
        records = _normalized_records(8)
        summary = TanneryShardReducer(generation_id=3).reduce_records(
            records, batch_key="b-rt", generation_id=3
        )
        restored = ShardExactSummary.from_dict(summary.to_dict())
        self.assertEqual(summary, restored)

    def test_quantize_fraction_half_even_ten_decimals(self) -> None:
        self.assertEqual(quantize_fraction(Fraction(1, 3), 10), Decimal("0.3333333333"))
        self.assertEqual(quantize_fraction(Fraction(2, 3), 10), Decimal("0.6666666667"))
        self.assertEqual(quantize_fraction(Fraction(0), 10), Decimal("0.0000000000"))

    def test_reset_generation_clears_accumulated_state(self) -> None:
        records = _normalized_records(6)
        reducer = TanneryShardReducer(generation_id=1)
        reducer.accumulate_batch("b-1", records, generation_id=1)
        self.assertEqual(reducer.current_summary().total.count, 6)
        reducer.reset_generation(4)
        self.assertEqual(reducer.generation_id, 4)
        self.assertEqual(reducer.current_summary().total.count, 0)
        self.assertEqual(reducer.active_batch_keys, ())


if __name__ == "__main__":
    unittest.main()

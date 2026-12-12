"""Unit tests for chrome_shrink_scale module."""

from __future__ import annotations

import unittest
from decimal import Decimal
from fractions import Fraction

from wetblue_tanning_batch.chrome_shrink_scale import (
    ChromeShrinkScaler,
    ScaleAnchor,
    ScalingFenceError,
    exact_median,
)
from wetblue_tanning_batch.drum_hide_ingest import (
    FEATURE_NAMES,
    DrumHideIngestor,
    IngestPolicy,
    RawDrumTelemetry,
)


def _make_samples(offset: Decimal = Decimal("0")) -> tuple:
    raw = [
        RawDrumTelemetry(
            tannery_drum=f"DRUM-0{(i % 2) + 1}",
            hide_bundle="LOT-01",
            sample_seq=i,
            stage_ts=100 + i,
            bath_ph=offset + Decimal("3.0") + Decimal(i) * Decimal("0.15"),
            cr2o3_offer_pct=offset + Decimal("1.8") + Decimal(i) * Decimal("0.1"),
            float_ratio=Decimal("0.75") + Decimal(i) * Decimal("0.05"),
            drum_rpm=Decimal("10.0") + Decimal(i) * Decimal("0.5"),
            liquor_temp_c=offset + Decimal("32.0") + Decimal(i) * Decimal("1.2"),
            shrink_temp_c=Decimal("99.5") + Decimal(i) * Decimal("0.4"),
        )
        for i in range(8)
    ]
    return DrumHideIngestor(IngestPolicy(shard_count=4)).ingest_batch(raw).samples


class TestChromeShrinkScale(unittest.TestCase):
    """Tests median-centered scaling, shift invariance, zero-spread, and fencing."""

    def test_large_offset_shift_invariance(self) -> None:
        base_samples = _make_samples(offset=Decimal("0"))
        shifted_samples = _make_samples(offset=Decimal("1000000000"))

        res_base = ChromeShrinkScaler(generation_id=1).fit_and_transform(base_samples)
        res_shift = ChromeShrinkScaler(generation_id=1).fit_and_transform(shifted_samples)

        self.assertEqual(res_base.anchor.spreads, res_shift.anchor.spreads)
        self.assertEqual(
            [r.scaled_features for r in res_base.records],
            [r.scaled_features for r in res_shift.records],
        )

    def test_zero_spread_and_empty_drum_guards(self) -> None:
        constant_raw = [
            RawDrumTelemetry(
                tannery_drum="DRUM-01",
                hide_bundle="LOT-CONST",
                sample_seq=i,
                stage_ts=200 + i,
                bath_ph=3.5,
                cr2o3_offer_pct=2.0,
                float_ratio=0.9,
                drum_rpm=12.0,
                liquor_temp_c=35.0,
                shrink_temp_c=101.0,
            )
            for i in range(4)
        ]
        const_samples = DrumHideIngestor().ingest_batch(constant_raw).samples
        scaler = ChromeShrinkScaler(generation_id=1)
        const_res = scaler.fit_and_transform(const_samples)
        self.assertEqual(const_res.zero_spread_features, FEATURE_NAMES)
        for rec in const_res.records:
            self.assertEqual(rec.scaled_features, tuple(Fraction(0) for _ in FEATURE_NAMES))

        empty_scaler = ChromeShrinkScaler(generation_id=1)
        empty_res = empty_scaler.fit_and_transform(())
        self.assertTrue(empty_res.empty_batch_guarded)
        self.assertEqual(empty_res.records, ())
        self.assertEqual(empty_res.anchor.sample_count, 0)

    def test_tied_median_falls_back_to_exact_rms_spread(self) -> None:
        raw = [
            RawDrumTelemetry(
                tannery_drum="DRUM-01",
                hide_bundle="LOT-TIE",
                sample_seq=i,
                stage_ts=300 + i,
                bath_ph=3.2 if i < 5 else 4.2,
                cr2o3_offer_pct=2.0 + i * 0.1,
                float_ratio=0.8 + i * 0.05,
                drum_rpm=11.0 + i * 0.2,
                liquor_temp_c=34.0 + i * 0.5,
                shrink_temp_c=100.0 + i * 0.2,
            )
            for i in range(6)
        ]
        samples = DrumHideIngestor().ingest_batch(raw).samples
        res = ChromeShrinkScaler(generation_id=1).fit_and_transform(samples)
        self.assertNotIn("bath_ph", res.zero_spread_features)
        self.assertGreater(res.anchor.spreads[0], Fraction(0))

    def test_anchor_roundtrip_serialization_preserves_exact_rationals(self) -> None:
        samples = _make_samples()
        anchor = ChromeShrinkScaler(generation_id=3).fit_anchor(samples, generation_id=3)
        restored = ScaleAnchor.from_dict(anchor.to_dict())
        self.assertEqual(anchor, restored)

    def test_fixed_anchor_micro_vs_full_transform_parity(self) -> None:
        samples = _make_samples()
        scaler = ChromeShrinkScaler(generation_id=1)
        anchor = scaler.fit_anchor(samples)
        full_records = scaler.transform(samples, anchor=anchor).records
        micro_records = (
            scaler.transform(samples[:3], anchor=anchor).records
            + scaler.transform(samples[3:6], anchor=anchor).records
            + scaler.transform(samples[6:], anchor=anchor).records
        )
        self.assertEqual(full_records, micro_records)

    def test_generation_fencing_and_rollback_reset(self) -> None:
        samples = _make_samples()
        scaler = ChromeShrinkScaler(generation_id=2)
        with self.assertRaises(ScalingFenceError):
            scaler.fit_anchor(samples, generation_id=1)
        anchor = scaler.fit_anchor(samples, generation_id=2)
        self.assertIsNotNone(scaler.active_anchor)
        scaler.reset_to_generation(4, anchor=None)
        self.assertEqual(scaler.generation_id, 4)
        self.assertIsNone(scaler.active_anchor)
        scaler.reset_to_generation(5, anchor=anchor)
        self.assertEqual(scaler.active_anchor.generation_id, 5)

    def test_exact_median_even_and_odd_lengths(self) -> None:
        self.assertEqual(exact_median([Fraction(5), Fraction(1), Fraction(3)]), Fraction(3))
        self.assertEqual(
            exact_median([Fraction(4), Fraction(1), Fraction(2), Fraction(3)]),
            Fraction(5, 2),
        )
        self.assertEqual(exact_median([]), Fraction(0))


if __name__ == "__main__":
    unittest.main()

"""Unit tests for drum_hide_ingest module."""

from __future__ import annotations

import unittest
from fractions import Fraction

from wetblue_tanning_batch.drum_hide_ingest import (
    DrumHideIngestor,
    IngestPolicy,
    IngestValidationError,
    RawDrumTelemetry,
    compute_canonical_shard,
)


def _sample_record(
    drum: str = "DRUM-01",
    bundle: str = "LOT-001",
    seq: int = 1,
    stage_ts: int = 500,
    bath_ph: object = 3.25,
    cr2o3: object = 2.05,
    float_ratio: object = 0.85,
    rpm: object = 12.0,
    temp_c: object = 34.5,
    shrink_ts: object = 101.2,
    is_padded: bool = False,
    mask_flag: int = 1,
) -> RawDrumTelemetry:
    return RawDrumTelemetry(
        tannery_drum=drum,
        hide_bundle=bundle,
        sample_seq=seq,
        stage_ts=stage_ts,
        bath_ph=bath_ph,
        cr2o3_offer_pct=cr2o3,
        float_ratio=float_ratio,
        drum_rpm=rpm,
        liquor_temp_c=temp_c,
        shrink_temp_c=shrink_ts,
        is_padded=is_padded,
        mask_flag=mask_flag,
    )


class TestDrumHideIngest(unittest.TestCase):
    """Tests telemetry validation, masking, causal cutoff, and canonical sharding."""

    def test_padding_and_empty_slot_mask_isolation(self) -> None:
        ingestor = DrumHideIngestor(IngestPolicy(shard_count=4))
        batch = [
            _sample_record(seq=1),
            _sample_record(seq=2, is_padded=True),
            _sample_record(seq=3, mask_flag=0),
            _sample_record(drum="", seq=4),
            _sample_record(bundle="   ", seq=5),
        ]
        report = ingestor.ingest_batch(batch)
        self.assertEqual(report.raw_count, 5)
        self.assertEqual(report.accepted_count, 1)
        self.assertEqual(report.masked_slots, 4)
        self.assertEqual(report.samples[0].sample_seq, 1)

    def test_non_finite_and_sentinel_rejection(self) -> None:
        ingestor = DrumHideIngestor(IngestPolicy(shard_count=4))
        batch = [
            _sample_record(seq=1),
            _sample_record(seq=2, bath_ph=float("nan")),
            _sample_record(seq=3, cr2o3=float("inf")),
            _sample_record(seq=4, temp_c="-inf"),
            _sample_record(seq=5, rpm=-9999.0),
            _sample_record(seq=6, shrink_ts=1e20),
            _sample_record(seq=7, float_ratio=None),
        ]
        report = ingestor.ingest_batch(batch)
        self.assertEqual(report.accepted_count, 1)
        self.assertEqual(report.non_finite_rejected, 6)

    def test_causal_stage_cutoff_prevents_future_leakage(self) -> None:
        ingestor = DrumHideIngestor(IngestPolicy(shard_count=4, cutoff_ts=600))
        batch = [
            _sample_record(seq=1, stage_ts=550),
            _sample_record(seq=2, stage_ts=600),
            _sample_record(seq=3, stage_ts=601),
            _sample_record(seq=4, stage_ts=950),
        ]
        report = ingestor.ingest_batch(batch)
        self.assertEqual(report.accepted_count, 2)
        self.assertEqual(report.future_cutoff_filtered, 2)
        self.assertEqual([s.sample_seq for s in report.samples], [1, 2])

    def test_canonical_sorting_and_deterministic_sharding(self) -> None:
        ingestor = DrumHideIngestor(IngestPolicy(shard_count=4))
        recs = [
            _sample_record(drum="DRUM-02", bundle="LOT-B", seq=5),
            _sample_record(drum="DRUM-01", bundle="LOT-A", seq=2),
            _sample_record(drum="DRUM-01", bundle="LOT-A", seq=1),
        ]
        report_a = ingestor.ingest_batch(recs)
        report_b = ingestor.ingest_batch(list(reversed(recs)))
        self.assertEqual(report_a.samples, report_b.samples)
        expected_shard = compute_canonical_shard("DRUM-01", "LOT-A", 1, 4)
        self.assertEqual(report_a.samples[0].shard_id, expected_shard)
        self.assertEqual(report_a.samples[0].features[0], Fraction(325, 100))

    def test_identical_duplicate_dropped_and_conflict_rejected(self) -> None:
        ingestor = DrumHideIngestor(IngestPolicy(shard_count=4))
        dup = _sample_record(seq=10)
        report = ingestor.ingest_batch([dup, dup])
        self.assertEqual(report.accepted_count, 1)
        self.assertEqual(report.duplicate_dropped, 1)

        conflict = _sample_record(seq=10, bath_ph=3.99)
        with self.assertRaises(IngestValidationError):
            ingestor.ingest_batch([dup, conflict])

    def test_partition_by_shard_preserves_all_samples(self) -> None:
        ingestor = DrumHideIngestor(IngestPolicy(shard_count=4))
        recs = [_sample_record(drum=f"DRUM-0{(i % 3) + 1}", seq=i) for i in range(12)]
        report = ingestor.ingest_batch(recs)
        partitions = ingestor.partition_by_shard(report.samples)
        flattened = sorted(
            (s for bucket in partitions.values() for s in bucket),
            key=lambda s: s.canonical_key,
        )
        self.assertEqual(tuple(flattened), report.samples)
        self.assertEqual(sum(report.shard_histogram.values()), 12)

    def test_payload_digest_invariant_to_record_order(self) -> None:
        ingestor = DrumHideIngestor(IngestPolicy(shard_count=4))
        recs = [_sample_record(seq=i, bath_ph=3.0 + i * 0.1) for i in range(4)]
        digest_fwd = ingestor.compute_payload_digest(recs)
        digest_rev = ingestor.compute_payload_digest(list(reversed(recs)))
        self.assertEqual(digest_fwd, digest_rev)
        mutated = list(recs)
        mutated[0] = _sample_record(seq=0, bath_ph=4.5)
        self.assertNotEqual(digest_fwd, ingestor.compute_payload_digest(mutated))


if __name__ == "__main__":
    unittest.main()

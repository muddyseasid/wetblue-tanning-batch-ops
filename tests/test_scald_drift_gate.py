"""Unit tests for scald_drift_gate module."""

from __future__ import annotations

import unittest
from decimal import Decimal
from fractions import Fraction

from wetblue_tanning_batch.chrome_shrink_scale.contracts import NormalizedHideRecord
from wetblue_tanning_batch.scald_drift_gate import (
    DriftGateSnapshot,
    DriftPolicy,
    RecipeVersionFenceError,
    ScaldDriftGate,
    normalize_stability_scores,
)
from wetblue_tanning_batch.tannery_shard_sum import TanneryShardReducer


def _make_record(
    drum: str,
    seq: int,
    z_val: Fraction,
    shrink_ts: Fraction,
) -> NormalizedHideRecord:
    return NormalizedHideRecord(
        tannery_drum=drum,
        hide_bundle="LOT-D1",
        sample_seq=seq,
        stage_ts=300 + seq,
        shard_id=seq % 4,
        scaled_features=(z_val, z_val / 2, Fraction(0), Fraction(0), z_val / 3),
        shrink_temp_c=shrink_ts,
        generation_id=1,
    )


class TestScaldDriftGate(unittest.TestCase):
    """Tests extreme logit normalization, outlier drum quarantine, and recipe fencing."""

    def test_extreme_logit_overflow_underflow_stability(self) -> None:
        high = normalize_stability_scores(
            {"DRUM-01": Decimal("10000"), "DRUM-02": Decimal("9999"), "DRUM-03": Decimal("9998")}
        )
        self.assertEqual(sum(high.values()), Decimal("1.0000000000"))
        self.assertGreater(high["DRUM-01"], high["DRUM-02"])
        self.assertGreater(high["DRUM-02"], high["DRUM-03"])

        low = normalize_stability_scores(
            {"DRUM-01": Decimal("-10000"), "DRUM-02": Decimal("-10001"), "DRUM-03": Decimal("-10200")}
        )
        self.assertEqual(sum(low.values()), Decimal("1.0000000000"))
        self.assertEqual(low["DRUM-03"], Decimal("0.0000000000"))
        self.assertGreater(low["DRUM-01"], low["DRUM-02"])

    def test_normalization_order_invariance(self) -> None:
        a = normalize_stability_scores({"DRUM-B": Decimal("1.2"), "DRUM-A": Decimal("0.4"), "DRUM-C": Decimal("1.2")})
        b = normalize_stability_scores({"DRUM-C": Decimal("1.2"), "DRUM-A": Decimal("0.4"), "DRUM-B": Decimal("1.2")})
        self.assertEqual(a, b)
        self.assertEqual(sum(a.values()), Decimal("1.0000000000"))

    def test_outlier_drum_quarantine_isolates_weights(self) -> None:
        records = [
            _make_record("DRUM-01", 1, Fraction(1, 5), Fraction(101)),
            _make_record("DRUM-02", 2, Fraction(2, 5), Fraction(1015, 10)),
            _make_record("DRUM-SCALD", 3, Fraction(9, 1), Fraction(82)),
        ]
        summary = TanneryShardReducer(generation_id=1).reduce_records(records)
        gate = ScaldDriftGate(recipe_version="cr-wb-2026.1", generation_id=1)
        snap = gate.evaluate_summary(summary)

        self.assertEqual([q.tannery_drum for q in snap.quarantined_drums], ["DRUM-SCALD"])
        self.assertEqual([a.tannery_drum for a in snap.active_drums], ["DRUM-01", "DRUM-02"])
        self.assertEqual(
            sum(a.normalized_weight for a in snap.active_drums),
            Decimal("1.0000000000"),
        )
        self.assertEqual(snap.gate_status, "WARN")

    def test_all_drums_quarantined_triggers_halt(self) -> None:
        records = [_make_record("DRUM-BAD", 1, Fraction(8, 1), Fraction(80))]
        summary = TanneryShardReducer(generation_id=1).reduce_records(records)
        gate = ScaldDriftGate(recipe_version="cr-wb-2026.1", generation_id=1)
        snap = gate.evaluate_summary(summary)
        self.assertEqual(snap.gate_status, "HALT")
        self.assertEqual(snap.active_drums, ())

    def test_recipe_version_and_generation_fencing(self) -> None:
        records = [_make_record("DRUM-01", 1, Fraction(1, 5), Fraction(101))]
        summary = TanneryShardReducer(generation_id=1).reduce_records(records)
        gate = ScaldDriftGate(recipe_version="cr-wb-2026.1", generation_id=1)

        with self.assertRaises(RecipeVersionFenceError):
            gate.evaluate_summary(summary, recipe_version="cr-wb-legacy")
        with self.assertRaises(RecipeVersionFenceError):
            gate.evaluate_summary(summary, generation_id=2)

    def test_rollback_reset_clears_quarantine_history(self) -> None:
        records = [
            _make_record("DRUM-01", 1, Fraction(1, 5), Fraction(101)),
            _make_record("DRUM-SCALD", 2, Fraction(9, 1), Fraction(80)),
        ]
        summary = TanneryShardReducer(generation_id=1).reduce_records(records)
        gate = ScaldDriftGate(recipe_version="cr-wb-2026.1", generation_id=1)
        gate.evaluate_summary(summary)
        self.assertEqual(len(gate.quarantined_drums), 1)

        gate.reset_for_rollback(generation_id=3, recipe_version="cr-wb-2026.1")
        self.assertEqual(gate.generation_id, 3)
        self.assertEqual(gate.quarantined_drums, ())
        self.assertEqual(gate.last_snapshot.gate_status, "PASS")

    def test_snapshot_roundtrip_serialization(self) -> None:
        records = [
            _make_record("DRUM-01", 1, Fraction(1, 10), Fraction(101)),
            _make_record("DRUM-02", 2, Fraction(2, 10), Fraction(1012, 10)),
        ]
        summary = TanneryShardReducer(generation_id=1).reduce_records(records)
        gate = ScaldDriftGate(
            recipe_version="cr-wb-2026.1",
            generation_id=1,
            policy=DriftPolicy(quarantine_z_threshold=Decimal("3.5")),
        )
        snap = gate.evaluate_summary(summary)
        restored = DriftGateSnapshot.from_dict(snap.to_dict())
        self.assertEqual(snap, restored)


if __name__ == "__main__":
    unittest.main()

"""Unit tests for liquor_grad_step module."""

from __future__ import annotations

import unittest
from fractions import Fraction

from wetblue_tanning_batch.chrome_shrink_scale import ChromeShrinkScaler
from wetblue_tanning_batch.drum_hide_ingest import (
    DrumHideIngestor,
    IngestPolicy,
    RawDrumTelemetry,
)
from wetblue_tanning_batch.liquor_grad_step import (
    ElasticNetConfig,
    ElasticNetWeights,
    GenerationFenceError,
    LiquorGradientStepper,
    soft_threshold,
)
from wetblue_tanning_batch.tannery_shard_sum import TanneryShardReducer


def _build_records(count: int = 10, target_shift: float = 0.0) -> tuple:
    raw = [
        RawDrumTelemetry(
            tannery_drum=f"DRUM-0{(i % 2) + 1}",
            hide_bundle="LOT-G1",
            sample_seq=i,
            stage_ts=200 + i,
            bath_ph=3.0 + i * 0.1,
            cr2o3_offer_pct=1.8 + i * 0.08,
            float_ratio=0.8 + (i % 3) * 0.05,
            drum_rpm=11.0 + i * 0.3,
            liquor_temp_c=33.0 + i * 0.7,
            shrink_temp_c=100.5 + target_shift + i * 0.5,
        )
        for i in range(count)
    ]
    samples = DrumHideIngestor(IngestPolicy(shard_count=4)).ingest_batch(raw).samples
    return ChromeShrinkScaler(generation_id=1).fit_and_transform(samples).records


class TestLiquorGradStep(unittest.TestCase):
    """Tests micro-batch gradient invariance, elastic-net regularization, and rollback wipe."""

    def test_micro_batch_vs_full_batch_step_exact_parity(self) -> None:
        records = _build_records(10)
        reducer = TanneryShardReducer(generation_id=1)

        stepper_full = LiquorGradientStepper()
        stepper_full.stage_summary(reducer.reduce_records(records), generation_id=1)
        receipt_full = stepper_full.commit_step(generation_id=1)

        stepper_micro = LiquorGradientStepper()
        for idx in range(0, len(records), 2):
            chunk_sum = reducer.reduce_records(records[idx : idx + 2])
            stepper_micro.stage_summary(chunk_sum, generation_id=1)
        receipt_micro = stepper_micro.commit_step(generation_id=1)

        self.assertEqual(receipt_full.weights_after, receipt_micro.weights_after)
        self.assertEqual(receipt_full.gradient_readout, receipt_micro.gradient_readout)
        self.assertEqual(receipt_micro.microbatches_merged, 5)

    def test_norm_clipping_engages_on_large_target_residual(self) -> None:
        records = _build_records(8, target_shift=60.0)
        summary = TanneryShardReducer(generation_id=1).reduce_records(records)
        cfg = ElasticNetConfig(max_grad_norm=Fraction(2, 1))
        stepper = LiquorGradientStepper(config=cfg)
        stepper.stage_summary(summary, generation_id=1)
        receipt = stepper.commit_step(generation_id=1)
        self.assertTrue(receipt.clipped)
        self.assertGreater(float(receipt.raw_grad_norm), 2.0)

    def test_stage_decay_learning_rate_decreases_monotonically(self) -> None:
        records = _build_records(6)
        summary = TanneryShardReducer(generation_id=1).reduce_records(records)
        stepper = LiquorGradientStepper()
        lrs = []
        for _ in range(3):
            stepper.stage_summary(summary, generation_id=1)
            lrs.append(stepper.commit_step(generation_id=1).learning_rate)
        self.assertGreater(lrs[0], lrs[1])
        self.assertGreater(lrs[1], lrs[2])

    def test_l1_soft_threshold_produces_exact_zero_sparsity(self) -> None:
        self.assertEqual(soft_threshold(Fraction(1, 1000), Fraction(2, 1000)), Fraction(0))
        self.assertEqual(soft_threshold(Fraction(-1, 1000), Fraction(2, 1000)), Fraction(0))
        self.assertEqual(soft_threshold(Fraction(5, 1000), Fraction(2, 1000)), Fraction(3, 1000))

        records = _build_records(6)
        summary = TanneryShardReducer(generation_id=1).reduce_records(records)
        cfg = ElasticNetConfig(l1_lambda=Fraction(50, 1), base_lr=Fraction(1, 10))
        stepper = LiquorGradientStepper(config=cfg)
        stepper.stage_summary(summary, generation_id=1)
        receipt = stepper.commit_step(generation_id=1)
        self.assertEqual(receipt.weights_after.weights, tuple(Fraction(0) for _ in range(5)))

    def test_rollback_wipes_staged_gradients_and_fences_stale_generation(self) -> None:
        records = _build_records(8)
        reducer = TanneryShardReducer(generation_id=1)
        sum1 = reducer.reduce_records(records[:4], generation_id=1)
        sum2 = reducer.reduce_records(records[4:], generation_id=2)

        stepper = LiquorGradientStepper()
        initial_w = stepper.weights
        stepper.stage_summary(sum1, generation_id=1)
        stepper.commit_step(generation_id=1, advance_generation_id=2)

        # Stage partial micro-batches in generation 2, then roll back to generation 1 under fence 3.
        stepper.stage_summary(sum2, generation_id=2)
        self.assertEqual(stepper.staged_state.staged_microbatches, 1)
        self.assertEqual(stepper.staged_state.staged_sample_count, 4)

        wiped = stepper.rollback_to(new_generation_id=3, restored_weights=initial_w)
        self.assertEqual(wiped, 1)
        self.assertEqual(stepper.staged_state.staged_microbatches, 0)
        self.assertEqual(stepper.staged_state.staged_sample_count, 0)
        self.assertEqual(stepper.weights.weights, initial_w.weights)
        self.assertEqual(stepper.weights.bias, initial_w.bias)

        with self.assertRaises(GenerationFenceError):
            stepper.stage_summary(sum2, generation_id=2)
        with self.assertRaises(GenerationFenceError):
            stepper.commit_step(generation_id=2)

    def test_empty_staged_commit_is_safe_noop(self) -> None:
        stepper = LiquorGradientStepper()
        before = stepper.weights
        receipt = stepper.commit_step(generation_id=1)
        self.assertEqual(receipt.sample_count, 0)
        self.assertEqual(receipt.weights_after, before)

    def test_weights_serialization_and_prediction(self) -> None:
        w = ElasticNetWeights(
            generation_id=2,
            step_index=3,
            weights=(Fraction(1, 2), Fraction(-1, 4), Fraction(0), Fraction(1, 5), Fraction(3, 10)),
            bias=Fraction(101, 1),
        )
        restored = ElasticNetWeights.from_dict(w.to_dict())
        self.assertEqual(w, restored)
        stepper = LiquorGradientStepper(initial_weights=restored)
        pred = stepper.predict_shrink_temp((Fraction(2), Fraction(4), Fraction(1), Fraction(0), Fraction(0)))
        self.assertEqual(pred, Fraction(101))


if __name__ == "__main__":
    unittest.main()

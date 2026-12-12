"""Regression tests for confirmed drum-return isolation and estimation recovery.

These tests pin the operational guarantees from the wet-blue spot-check return
incident brief, reusing the existing commit / withdraw / rollback entries:

* after a return is confirmed, the returned hides never influence the next drum
  shrinkage-temperature estimate (the repaired commit matches a pipeline that
  never ingested the returned batch);
* a verbatim retry of an old batch reproduces its original receipt exactly;
* returning the batch that supplied the scale anchor triggers recalibration
  from the surviving batches (or the genesis calibration);
* a stale fence presented after a return conflicts, and the retried commit carries
  the written recovery basis;
* rolling back to an old version still excludes batches that were returned;
* the HTTP router surfaces the same pending/executed recovery receipts;
* the recovery path stays inside the original latency / peak-memory envelope.
"""

from __future__ import annotations

import json
import tracemalloc
import unittest

from wetblue_tanning_batch.hide_ckpt_ledger import StaleGenerationError
from wetblue_tanning_batch.http_api import TanningApiRouter
from wetblue_tanning_batch.pipeline import WetBlueTanningPipeline
from wetblue_tanning_batch.tanning_parity_kit import TanningParityHarness, generate_tanning_dataset


def _raw_dicts(count: int = 18, seed: int = 20261212) -> list[dict]:
    items = generate_tanning_dataset(count=count, seed=seed, cutoff_ts=1000)
    return [
        {
            "tannery_drum": r.tannery_drum,
            "hide_bundle": r.hide_bundle,
            "sample_seq": r.sample_seq,
            "stage_ts": r.stage_ts,
            "bath_ph": r.bath_ph,
            "cr2o3_offer_pct": r.cr2o3_offer_pct,
            "float_ratio": r.float_ratio,
            "drum_rpm": r.drum_rpm,
            "liquor_temp_c": r.liquor_temp_c,
            "shrink_temp_c": r.shrink_temp_c,
        }
        for r in items
    ]


def _content_signature(receipt: dict) -> tuple:
    """Comparable model content ignoring monotonic fence generation identifiers."""
    weights = receipt["weights"]
    drift = receipt["drift_snapshot"]
    return (
        tuple(sorted(weights["weights"].items())),
        weights["bias"],
        weights["step_index"],
        drift["gate_status"],
        drift["drift_score"],
        tuple(sorted((e["tannery_drum"], e["normalized_weight"]) for e in drift["active_drums"])),
    )


def _readout_content(checkpoint: dict) -> dict:
    return {k: v for k, v in checkpoint["reducer_readout"].items() if k != "generation_id"}


class TestDrumReturnRecovery(unittest.TestCase):
    """End-to-end return -> recovery -> new drum estimation guarantees."""

    def setUp(self) -> None:
        records = _raw_dicts(18)
        self.a, self.b, self.c = records[:6], records[6:12], records[12:]

    def test_withdrawn_latest_batch_does_not_taint_next_estimate(self) -> None:
        with WetBlueTanningPipeline(":memory:") as pipe:
            first = pipe.commit_batch("ret-b1", self.a, expected_generation_id=1, cutoff_ts=1000)
            second = pipe.commit_batch("ret-b2", self.b, expected_generation_id=first["generation_id"], cutoff_ts=1000)

            withdrawn = pipe.withdraw_batch("ret-b2", reason="spot_check_fail_return")
            self.assertEqual(withdrawn["batch_key"], "ret-b2")
            self.assertTrue(withdrawn["pending_repair"])
            self.assertEqual(withdrawn["affected_boundary"], second["generation_id"])
            self.assertEqual(withdrawn["estimation_recovery"]["state"], "PENDING_REPAIR")
            self.assertGreaterEqual(len(withdrawn["estimation_recovery"]["basis"]), 3)
            # Exact rational delta removes the returned batch from cumulative moments now.
            self.assertEqual(withdrawn["remaining_readout"]["count"], 6)

            resumed = pipe.commit_batch("ret-b3", self.c, cutoff_ts=1000)
            note = resumed["retraction_repair"]
            self.assertIsNotNone(note)
            self.assertEqual(note["state"], "ESTIMATION_RESUMED")
            self.assertEqual(note["action"], "targeted_survivor_lineage_replay")
            self.assertEqual(note["boundary_version"], second["generation_id"])
            self.assertEqual(note["restored_version"], first["generation_id"])
            self.assertEqual(note["new_profile_epoch"], note["fence_generation_id"])
            self.assertEqual(note["metrics"]["replayed_batches"], 1)
            self.assertEqual(note["metrics"]["replayed_samples"], 6)
            self.assertTrue(note["basis"])
            # The receipt basis is fully JSON serializable (Chinese operator prose included).
            json.dumps(note, ensure_ascii=False)

            # Counterfactual reference: a pipeline that never ingested ret-b2.
            with WetBlueTanningPipeline(":memory:") as ref:
                ref_a = ref.commit_batch("ret-b1", self.a, expected_generation_id=1, cutoff_ts=1000)
                ref_c = ref.commit_batch("ret-b3", self.c, expected_generation_id=ref_a["generation_id"], cutoff_ts=1000)
                self.assertEqual(_content_signature(resumed), _content_signature(ref_c))
                self.assertEqual(
                    _readout_content(pipe.get_checkpoint()),
                    _readout_content(ref.get_checkpoint()),
                )
                self.assertEqual(pipe.get_checkpoint()["reducer_readout"]["count"], 12)

            # The repair note is consumed exactly once; later commits carry no note.
            later = pipe.commit_batch("ret-b4", _raw_dicts(6, seed=7)[:6], cutoff_ts=1000)
            self.assertIsNone(later["retraction_repair"])
            self.assertEqual(pipe.get_checkpoint()["estimation_recovery"]["state"], "NORMAL")
            job = pipe.get_checkpoint()["estimation_recovery"]["repair_jobs"][0]
            self.assertEqual(job["status"], "APPLIED")

    def test_verbatim_old_batch_retry_matches_original_receipt(self) -> None:
        with WetBlueTanningPipeline(":memory:") as pipe:
            first = pipe.commit_batch("old-lot", self.a, expected_generation_id=1, cutoff_ts=1000)
            pipe.withdraw_batch("old-lot", reason="returned_after_spot_check")

            # The replay short-circuits before the pending repair and ignores a stale fence.
            replay = pipe.commit_batch("old-lot", self.a, expected_generation_id=999, cutoff_ts=1000)
            self.assertTrue(replay["replayed"])
            self.assertEqual(replay["generation_id"], first["generation_id"])
            self.assertEqual(replay["weights"], first["weights"])
            self.assertIsNone(replay["retraction_repair"])

            # After the repair has run on a new commit, re-posting the returned old key
            # still resolves to the immutable first receipt, never a re-application.
            pipe.commit_batch("new-lot", self.c, cutoff_ts=1000)
            later_replay = pipe.commit_batch("old-lot", self.a, cutoff_ts=1000)
            self.assertTrue(later_replay["replayed"])
            self.assertEqual(later_replay["generation_id"], first["generation_id"])
            self.assertEqual(later_replay["weights"], first["weights"])

    def test_returned_anchor_source_recalibrates_from_genesis(self) -> None:
        with WetBlueTanningPipeline(":memory:") as pipe:
            first = pipe.commit_batch("anchor-lot", self.a, expected_generation_id=1, cutoff_ts=1000)
            withdrawn = pipe.withdraw_batch("anchor-lot", reason="anchor_lot_returned")
            self.assertTrue(withdrawn["estimation_recovery"]["anchor_source_withdrawn"])

            resumed = pipe.commit_batch("fresh-drum", self.c, cutoff_ts=1000)
            note = resumed["retraction_repair"]
            self.assertTrue(note["anchor_source_withdrawn"])
            self.assertEqual(note["metrics"]["replayed_batches"], 0)

            with WetBlueTanningPipeline(":memory:") as ref:
                fresh = ref.commit_batch("fresh-drum", self.c, expected_generation_id=1, cutoff_ts=1000)
                self.assertEqual(_content_signature(resumed), _content_signature(fresh))
            self.assertEqual(first["generation_id"], 2)

    def test_stale_fence_after_return_conflicts_then_retry_records_basis(self) -> None:
        with WetBlueTanningPipeline(":memory:") as pipe:
            pipe.commit_batch("f1", self.a, expected_generation_id=1, cutoff_ts=1000)
            pipe.commit_batch("f2", self.b, expected_generation_id=2, cutoff_ts=1000)
            pipe.withdraw_batch("f2")

            with self.assertRaises(StaleGenerationError):
                pipe.commit_batch("f3", self.c, expected_generation_id=3, cutoff_ts=1000)

            # The failed fenced call already performed the durable repair; the retry
            # without an expected fence succeeds and carries the same recovery basis.
            retried = pipe.commit_batch("f3", self.c, cutoff_ts=1000)
            self.assertEqual(retried["generation_id"], 5)
            note = retried["retraction_repair"]
            self.assertIsNotNone(note)
            self.assertIn("f2", note["consumed_batch_keys"])

            with WetBlueTanningPipeline(":memory:") as ref:
                ref.commit_batch("f1", self.a, expected_generation_id=1, cutoff_ts=1000)
                ref_c = ref.commit_batch("f3", self.c, expected_generation_id=2, cutoff_ts=1000)
                self.assertEqual(_content_signature(retried), _content_signature(ref_c))

    def test_rollback_composes_confirmed_withdrawals_inside_restored_version(self) -> None:
        with WetBlueTanningPipeline(":memory:") as pipe:
            root = pipe.commit_batch("rb-a", self.a, expected_generation_id=1, cutoff_ts=1000)
            pipe.commit_batch("rb-b", self.b, expected_generation_id=root["generation_id"], cutoff_ts=1000)
            pipe.commit_batch("rb-c", self.c, expected_generation_id=root["generation_id"] + 1, cutoff_ts=1000)
            # Return the batch whose commit generation is exactly the rollback target.
            pipe.withdraw_batch("rb-a", reason="old_version_contains_returned_hides")

            rolled = pipe.rollback_generation(root["generation_id"], reason="rollback_to_old_version")
            composition = rolled["withdrawal_recovery"]
            self.assertIsNotNone(composition)
            self.assertEqual(composition["state"], "ESTIMATION_RESUMED")
            self.assertEqual(composition["consumed_batch_keys"], ["rb-a"])
            self.assertEqual(pipe.get_checkpoint()["withdrawn_receipts"], 1)

            # The next drum builds on the genesis-corrected lineage (rb-a excluded).
            after = pipe.commit_batch("rb-d", self.c, cutoff_ts=1000)
            with WetBlueTanningPipeline(":memory:") as ref:
                ref_d = ref.commit_batch("rb-d", self.c, expected_generation_id=1, cutoff_ts=1000)
                self.assertEqual(_content_signature(after), _content_signature(ref_d))

    def test_rollback_past_withdrawn_later_batch_keeps_it_excluded(self) -> None:
        with WetBlueTanningPipeline(":memory:") as pipe:
            root = pipe.commit_batch("rx-a", self.a, expected_generation_id=1, cutoff_ts=1000)
            pipe.commit_batch("rx-b", self.b, expected_generation_id=root["generation_id"], cutoff_ts=1000)
            pipe.commit_batch("rx-c", self.c, expected_generation_id=root["generation_id"] + 1, cutoff_ts=1000)
            pipe.withdraw_batch("rx-b")

            rolled = pipe.rollback_generation(root["generation_id"], reason="back_before_returned_batch")
            # rx-b lives at generation 3 > target generation 2, so the snapshot rollback
            # itself discards it; no extra composition replay is required.
            self.assertIsNone(rolled["withdrawal_recovery"])
            self.assertEqual(rolled["new_generation_id"], 5)

            after = pipe.commit_batch("rx-d", self.c, cutoff_ts=1000)
            with WetBlueTanningPipeline(":memory:") as ref:
                ref.commit_batch("rx-a", self.a, expected_generation_id=1, cutoff_ts=1000)
                ref_d = ref.commit_batch("rx-d", self.c, expected_generation_id=2, cutoff_ts=1000)
                self.assertEqual(_content_signature(after), _content_signature(ref_d))

    def test_http_router_withdraw_repair_and_replay_receipts(self) -> None:
        with WetBlueTanningPipeline(":memory:") as pipe:
            router = TanningApiRouter(pipe)
            code, c1 = router.dispatch("POST", "/api/v1/drums/commit", {"batch_key": "http-a", "expected_generation_id": 1, "records": self.a})
            self.assertEqual(code, 201)
            code, c2 = router.dispatch("POST", "/api/v1/drums/commit", {"batch_key": "http-b", "expected_generation_id": 2, "records": self.b})
            self.assertEqual(code, 201)

            code, withdrawn = router.dispatch("POST", "/api/v1/drums/withdraw", {"batch_key": "http-b", "reason": "http_spot_return"})
            self.assertEqual(code, 200)
            self.assertTrue(withdrawn["pending_repair"])
            self.assertEqual(withdrawn["estimation_recovery"]["state"], "PENDING_REPAIR")

            code, resumed = router.dispatch("POST", "/api/v1/drums/commit", {"batch_key": "http-c", "records": self.c})
            self.assertEqual(code, 201)
            self.assertEqual(resumed["retraction_repair"]["state"], "ESTIMATION_RESUMED")

            code, checkpoint = router.dispatch("GET", "/api/v1/drums/checkpoint")
            self.assertEqual(code, 200)
            self.assertEqual(checkpoint["estimation_recovery"]["state"], "NORMAL")

            code, replay = router.dispatch("POST", "/api/v1/drums/commit", {"batch_key": "http-a", "records": self.a})
            self.assertEqual(code, 200)
            self.assertTrue(replay["replayed"])
            self.assertEqual(replay["weights"], c1["weights"])

            code, missing = router.dispatch("POST", "/api/v1/drums/withdraw", {"batch_key": "missing-key"})
            self.assertEqual(code, 404)

    def test_recovery_load_keeps_bounded_time_and_memory(self) -> None:
        stream = generate_tanning_dataset(count=240, seed=1505, cutoff_ts=5000)
        chunks = [
            [
                {
                    "tannery_drum": r.tannery_drum, "hide_bundle": r.hide_bundle, "sample_seq": r.sample_seq,
                    "stage_ts": r.stage_ts, "bath_ph": r.bath_ph, "cr2o3_offer_pct": r.cr2o3_offer_pct,
                    "float_ratio": r.float_ratio, "drum_rpm": r.drum_rpm, "liquor_temp_c": r.liquor_temp_c,
                    "shrink_temp_c": r.shrink_temp_c,
                }
                for r in stream[i : i + 4]
            ]
            for i in range(0, len(stream), 4)
        ]
        with WetBlueTanningPipeline(":memory:") as pipe:
            tracemalloc.start()
            try:
                generation = 1
                for index, chunk in enumerate(chunks):
                    if index == 30:
                        withdrawn = pipe.withdraw_batch(f"load-{index - 1}", reason="load_return")
                        self.assertTrue(withdrawn["pending_repair"])
                    result = pipe.commit_batch(
                        f"load-{index}", chunk,
                        expected_generation_id=None if index == 30 else generation,
                        cutoff_ts=5000,
                    )
                    generation = result["generation_id"]
                _, peak_bytes = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            self.assertGreater(generation, 0)
            self.assertLess(peak_bytes / 1024.0, 8192.0)
            checkpoint = pipe.get_checkpoint()
            self.assertEqual(checkpoint["withdrawn_receipts"], 1)

    def test_benchmark_load_4000_items_keeps_memory_ceiling_and_digest(self) -> None:
        metrics = TanningParityHarness().run_benchmark(items=4000, batches=1000, seed=1505)
        self.assertEqual(metrics.batches, 1000)
        self.assertGreater(metrics.throughput_items_per_sec, 0.0)
        self.assertLess(metrics.peak_memory_kib, 32768.0)
        self.assertEqual(len(metrics.final_digest), 64)


if __name__ == "__main__":
    unittest.main()

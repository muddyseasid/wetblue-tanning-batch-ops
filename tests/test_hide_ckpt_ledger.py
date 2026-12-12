"""Unit tests for hide_ckpt_ledger SQLite WAL persistence module."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from wetblue_tanning_batch.hide_ckpt_ledger import (
    BatchIdempotencyConflictError,
    HideCheckpointLedger,
    LedgerError,
    LedgerNotFoundError,
    StaleGenerationError,
)


def _dummy_payloads(step: int = 0) -> tuple[dict, dict, dict, dict]:
    weights = {"generation_id": 1, "step_index": step, "weights": ["0/1"] * 5, "bias": "100/1"}
    anchor = {
        "generation_id": 1,
        "sample_count": 4,
        "medians": ["0/1"] * 5,
        "spreads": ["1/1"] * 5,
        "zero_spread_features": [],
    }
    drift = {
        "generation_id": 1,
        "recipe_version": "cr-wb-2026.1",
        "gate_status": "PASS",
        "drift_score": "0.1000000000",
        "active_drums": [],
        "quarantined_drums": [],
    }
    summary = {"generation_id": 1, "total": {"count": 4}, "per_drum": {}, "batch_keys": []}
    return (weights, anchor, drift, summary)


class TestHideCkptLedger(unittest.TestCase):
    """Tests SQLite WAL mode, optimistic locking, idempotency, withdrawal, and rollback."""

    def test_wal_journal_mode_enabled_on_disk_database(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "tanning_ledger.sqlite3"
            with HideCheckpointLedger(db_file) as ledger:
                self.assertEqual(ledger.journal_mode(), "wal")
                w, a, d, _ = _dummy_payloads(0)
                gen = ledger.bootstrap_if_empty("cr-wb-2026.1", w, a, d)
                self.assertEqual(gen.generation_id, 1)
                self.assertEqual(gen.status, "ACTIVE")

    def test_optimistic_generation_lock_rejects_stale_writer(self) -> None:
        w0, a0, d0, s0 = _dummy_payloads(0)
        w1, a1, d1, s1 = _dummy_payloads(1)
        with HideCheckpointLedger(":memory:") as ledger:
            ledger.bootstrap_if_empty("cr-wb-2026.1", w0, a0, d0)
            res = ledger.commit_generation("b-1", "dig-1", 1, "cr-wb-2026.1", 4, s0, w1, a1, d1)
            self.assertEqual(res.generation.generation_id, 2)

            with self.assertRaises(StaleGenerationError):
                ledger.commit_generation("b-2", "dig-2", 1, "cr-wb-2026.1", 4, s1, w1, a1, d1)

    def test_idempotent_replay_and_digest_conflict_detection(self) -> None:
        w0, a0, d0, s0 = _dummy_payloads(0)
        w1, a1, d1, _ = _dummy_payloads(1)
        with HideCheckpointLedger(":memory:") as ledger:
            ledger.bootstrap_if_empty("cr-wb-2026.1", w0, a0, d0)
            first = ledger.commit_generation("b-idem", "digest-same", 1, "cr-wb-2026.1", 4, s0, w1, a1, d1)
            self.assertFalse(first.replayed)

            replay = ledger.commit_generation("b-idem", "digest-same", 1, "cr-wb-2026.1", 4, s0, w1, a1, d1)
            self.assertTrue(replay.replayed)
            self.assertEqual(replay.generation.generation_id, first.generation.generation_id)
            self.assertEqual(len(ledger.list_generations()), 2)

            with self.assertRaises(BatchIdempotencyConflictError):
                ledger.commit_generation("b-idem", "digest-different", 2, "cr-wb-2026.1", 4, s0, w1, a1, d1)

    def test_late_withdrawal_and_double_withdrawal_guard(self) -> None:
        w0, a0, d0, s0 = _dummy_payloads(0)
        w1, a1, d1, _ = _dummy_payloads(1)
        with HideCheckpointLedger(":memory:") as ledger:
            ledger.bootstrap_if_empty("cr-wb-2026.1", w0, a0, d0)
            ledger.commit_generation("b-late", "dig-late", 1, "cr-wb-2026.1", 4, s0, w1, a1, d1)
            wd = ledger.record_withdrawal("b-late", expected_generation_id=2, reason="ph_drift", delta_payload=s0)
            self.assertEqual(wd.batch_key, "b-late")
            self.assertEqual(len(ledger.list_receipts(status="WITHDRAWN")), 1)

            with self.assertRaises(LedgerError):
                ledger.record_withdrawal("b-late", expected_generation_id=2, reason="repeat", delta_payload=s0)

    def test_rollback_restores_target_and_fences_superseded_generations(self) -> None:
        w0, a0, d0, s0 = _dummy_payloads(0)
        w1, a1, d1, s1 = _dummy_payloads(1)
        w2, a2, d2, s2 = _dummy_payloads(2)
        with HideCheckpointLedger(":memory:") as ledger:
            ledger.bootstrap_if_empty("cr-wb-2026.1", w0, a0, d0)
            c1 = ledger.commit_generation("b-1", "dig-1", 1, "cr-wb-2026.1", 4, s0, w1, a1, d1)
            c2 = ledger.commit_generation("b-2", "dig-2", c1.generation.generation_id, "cr-wb-2026.1", 4, s1, w2, a2, d2)
            self.assertEqual(c2.generation.generation_id, 3)

            rb = ledger.rollback_to_generation(2, reason="bad_batch_2")
            self.assertEqual(rb.new_active_generation.generation_id, 4)
            self.assertEqual(rb.new_active_generation.restored_from_generation_id, 2)
            self.assertEqual(rb.new_active_generation.step_index, 1)
            self.assertEqual(rb.rolled_back_batch_keys, ("b-2",))

            with self.assertRaises(StaleGenerationError):
                ledger.commit_generation("b-stale", "dig-3", 3, "cr-wb-2026.1", 4, s2, w2, a2, d2)

    def test_missing_generation_and_missing_batch_raise_not_found(self) -> None:
        w0, a0, d0, s0 = _dummy_payloads(0)
        with HideCheckpointLedger(":memory:") as ledger:
            ledger.bootstrap_if_empty("cr-wb-2026.1", w0, a0, d0)
            with self.assertRaises(LedgerNotFoundError):
                ledger.get_generation(99)
            with self.assertRaises(LedgerNotFoundError):
                ledger.rollback_to_generation(99)
            with self.assertRaises(LedgerNotFoundError):
                ledger.record_withdrawal("missing-key", 1, "none", s0)

    def test_ledger_persistence_reopens_active_generation(self) -> None:
        w0, a0, d0, s0 = _dummy_payloads(0)
        w1, a1, d1, _ = _dummy_payloads(1)
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "reopen.sqlite3"
            with HideCheckpointLedger(db_file) as first_conn:
                first_conn.bootstrap_if_empty("cr-wb-2026.1", w0, a0, d0)
                first_conn.commit_generation("b-persist", "dig-p", 1, "cr-wb-2026.1", 4, s0, w1, a1, d1)
            with HideCheckpointLedger(db_file) as second_conn:
                active = second_conn.get_active_generation()
                self.assertEqual(active.generation_id, 2)
                self.assertEqual(len(second_conn.list_receipts(status="COMMITTED")), 1)


if __name__ == "__main__":
    unittest.main()

"""SQLite WAL ledger with BEGIN IMMEDIATE optimistic locks, idempotency, and rollback."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Callable, TypeVar

from wetblue_tanning_batch.hide_ckpt_ledger.contracts import (
    BatchIdempotencyConflictError,
    CommitReceipt,
    DrumReceipt,
    GenerationRecord,
    LedgerError,
    LedgerNotFoundError,
    RepairJobRecord,
    RollbackReceipt,
    StaleGenerationError,
    WithdrawalRecord,
)

_T = TypeVar("_T")

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS tanning_generations (
    generation_id INTEGER PRIMARY KEY, parent_generation_id INTEGER,
    restored_from_generation_id INTEGER, recipe_version TEXT NOT NULL,
    step_index INTEGER NOT NULL, weights_json TEXT NOT NULL,
    scale_anchor_json TEXT NOT NULL, drift_snapshot_json TEXT NOT NULL,
    status TEXT NOT NULL, created_seq INTEGER NOT NULL, notes TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS drum_receipts (
    batch_key TEXT PRIMARY KEY, generation_id INTEGER NOT NULL,
    payload_digest TEXT NOT NULL, sample_count INTEGER NOT NULL,
    summary_json TEXT NOT NULL, status TEXT NOT NULL, committed_seq INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS withdrawn_drums (
    withdrawal_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_key TEXT UNIQUE NOT NULL,
    generation_id INTEGER NOT NULL, reason TEXT NOT NULL,
    delta_json TEXT NOT NULL, withdrawn_seq INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS withdrawal_repairs (
    repair_id INTEGER PRIMARY KEY AUTOINCREMENT,
    boundary_generation_id INTEGER NOT NULL,
    restore_generation_id INTEGER,
    fence_generation_id INTEGER,
    withdrawal_ids_json TEXT NOT NULL,
    batch_keys_json TEXT NOT NULL,
    mode TEXT NOT NULL, status TEXT NOT NULL,
    decision_json TEXT NOT NULL, created_seq INTEGER NOT NULL
);
"""

_INSERT_GEN = (
    "INSERT INTO tanning_generations (generation_id, parent_generation_id, "
    "restored_from_generation_id, recipe_version, step_index, weights_json, "
    "scale_anchor_json, drift_snapshot_json, status, created_seq, notes) "
    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?, ?)"
)


class HideCheckpointLedger:
    """Persistent SQLite WAL ledger for generations, drum receipts, and withdrawals."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self._db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            for pragma in ("journal_mode=WAL", "synchronous=NORMAL", "foreign_keys=ON", "busy_timeout=5000"):
                self._conn.execute(f"PRAGMA {pragma}")
            self._conn.executescript(_SCHEMA_SQL)

    def journal_mode(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode").fetchone()
            return str(row[0]).lower() if row else ""

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> HideCheckpointLedger:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _run_immediate(self, fn: Callable[[], _T]) -> _T:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                result = fn()
                self._conn.execute("COMMIT")
                return result
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def bootstrap_if_empty(
        self, recipe_version: str, weights_payload: dict[str, Any],
        scale_anchor_payload: dict[str, Any], drift_snapshot_payload: dict[str, Any],
        notes: str = "initial_bootstrap",
    ) -> GenerationRecord:
        """Initialize generation 1 inside BEGIN IMMEDIATE if ledger is empty."""
        def _op() -> GenerationRecord:
            existing = self._active_row()
            if existing is not None:
                return self._row_to_generation(existing)
            self._insert_generation(1, None, None, recipe_version, weights_payload, scale_anchor_payload, drift_snapshot_payload, 1, notes)
            return self._row_to_generation(self._conn.execute("SELECT * FROM tanning_generations WHERE generation_id = 1").fetchone())
        return self._run_immediate(_op)

    def get_active_generation(self) -> GenerationRecord:
        with self._lock:
            row = self._active_row()
            if row is None:
                raise LedgerNotFoundError("No active generation in checkpoint ledger")
            return self._row_to_generation(row)

    def get_generation(self, generation_id: int) -> GenerationRecord:
        with self._lock:
            row = self._conn.execute("SELECT * FROM tanning_generations WHERE generation_id = ?", (generation_id,)).fetchone()
            if row is None:
                raise LedgerNotFoundError(f"Generation {generation_id} not found")
            return self._row_to_generation(row)

    def list_generations(self) -> tuple[GenerationRecord, ...]:
        with self._lock:
            return tuple(self._row_to_generation(r) for r in self._conn.execute("SELECT * FROM tanning_generations ORDER BY generation_id ASC").fetchall())

    def list_receipts(self, status: str | None = None) -> tuple[DrumReceipt, ...]:
        with self._lock:
            sql = "SELECT * FROM drum_receipts ORDER BY committed_seq ASC" if status is None else "SELECT * FROM drum_receipts WHERE status = ? ORDER BY committed_seq ASC"
            rows = self._conn.execute(sql, () if status is None else (status,)).fetchall()
            return tuple(self._row_to_receipt(r) for r in rows)

    def count_receipts(self, status: str | None = None) -> int:
        """Count receipts without deserializing their summary JSON."""
        with self._lock:
            if status is None:
                row = self._conn.execute("SELECT COUNT(*) AS c FROM drum_receipts").fetchone()
            else:
                row = self._conn.execute("SELECT COUNT(*) AS c FROM drum_receipts WHERE status = ?", (status,)).fetchone()
            return int(row["c"])

    def list_receipt_refs(self, status: str | None = "COMMITTED") -> tuple[tuple[str, int, int, int], ...]:
        """Return lightweight ``(batch_key, generation_id, sample_count, committed_seq)`` refs."""
        with self._lock:
            if status is None:
                rows = self._conn.execute(
                    "SELECT batch_key, generation_id, sample_count, committed_seq FROM drum_receipts ORDER BY committed_seq ASC"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT batch_key, generation_id, sample_count, committed_seq FROM drum_receipts WHERE status = ? ORDER BY committed_seq ASC",
                    (status,),
                ).fetchall()
            return tuple((str(r["batch_key"]), int(r["generation_id"]), int(r["sample_count"]), int(r["committed_seq"])) for r in rows)

    def list_withdrawals(self) -> tuple[WithdrawalRecord, ...]:
        with self._lock:
            return tuple(self._row_to_withdrawal(r) for r in self._conn.execute("SELECT * FROM withdrawn_drums ORDER BY withdrawal_id ASC").fetchall())

    def count_withdrawals(self) -> int:
        """Count withdrawal audit rows without deserializing delta JSON."""
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) AS c FROM withdrawn_drums").fetchone()["c"])

    def inspect_batch_key(self, batch_key: str, payload_digest: str) -> DrumReceipt | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM drum_receipts WHERE batch_key = ?", (batch_key,)).fetchone()
            if row is None:
                return None
            if row["payload_digest"] != payload_digest:
                raise BatchIdempotencyConflictError(f"Batch key '{batch_key}' conflicts with existing digest")
            return self._row_to_receipt(row)

    def get_receipt(self, batch_key: str) -> DrumReceipt | None:
        """Return the persisted receipt for a batch key regardless of its status."""
        with self._lock:
            row = self._conn.execute("SELECT * FROM drum_receipts WHERE batch_key = ?", (batch_key,)).fetchone()
            return self._row_to_receipt(row) if row is not None else None

    def commit_generation(
        self, batch_key: str, payload_digest: str, expected_generation_id: int, recipe_version: str,
        sample_count: int, summary_payload: dict[str, Any], weights_payload: dict[str, Any],
        scale_anchor_payload: dict[str, Any], drift_snapshot_payload: dict[str, Any], notes: str = "drum_batch_commit",
    ) -> CommitReceipt:
        """Atomically persist a new generation and drum receipt under optimistic lock."""
        def _op() -> CommitReceipt:
            existing = self._conn.execute("SELECT * FROM drum_receipts WHERE batch_key = ?", (batch_key,)).fetchone()
            if existing is not None:
                if existing["payload_digest"] != payload_digest:
                    raise BatchIdempotencyConflictError(f"Batch key '{batch_key}' conflicts with existing digest")
                gen_row = self._conn.execute("SELECT * FROM tanning_generations WHERE generation_id = ?", (existing["generation_id"],)).fetchone()
                return CommitReceipt(self._row_to_receipt(existing), self._row_to_generation(gen_row), True)

            active_id = self._require_active_id(expected_generation_id)
            new_gen, next_seq = self._next_ids()
            self._conn.execute("UPDATE tanning_generations SET status = 'SUPERSEDED' WHERE generation_id = ?", (active_id,))
            self._insert_generation(
                new_gen, active_id, None, recipe_version, dict(weights_payload, generation_id=new_gen),
                dict(scale_anchor_payload, generation_id=new_gen), dict(drift_snapshot_payload, generation_id=new_gen), next_seq, notes,
            )
            self._conn.execute(
                "INSERT INTO drum_receipts (batch_key, generation_id, payload_digest, sample_count, summary_json, status, committed_seq) "
                "VALUES (?, ?, ?, ?, ?, 'COMMITTED', ?)",
                (batch_key, new_gen, payload_digest, sample_count, json.dumps(dict(summary_payload, generation_id=new_gen), sort_keys=True), next_seq),
            )
            r_row = self._conn.execute("SELECT * FROM drum_receipts WHERE batch_key = ?", (batch_key,)).fetchone()
            g_row = self._conn.execute("SELECT * FROM tanning_generations WHERE generation_id = ?", (new_gen,)).fetchone()
            return CommitReceipt(self._row_to_receipt(r_row), self._row_to_generation(g_row), False)
        return self._run_immediate(_op)

    def record_withdrawal(
        self, batch_key: str, expected_generation_id: int, reason: str, delta_payload: dict[str, Any]
    ) -> WithdrawalRecord:
        """Mark a committed drum batch withdrawn inside BEGIN IMMEDIATE."""
        def _op() -> WithdrawalRecord:
            active_id = self._require_active_id(expected_generation_id)
            receipt_row = self._conn.execute("SELECT * FROM drum_receipts WHERE batch_key = ?", (batch_key,)).fetchone()
            if receipt_row is None:
                raise LedgerNotFoundError(f"Batch key '{batch_key}' not found")
            if receipt_row["status"] != "COMMITTED":
                raise LedgerError(f"Batch key '{batch_key}' has status '{receipt_row['status']}'")
            next_seq = int(self._conn.execute("SELECT COALESCE(MAX(withdrawn_seq), 0) AS s FROM withdrawn_drums").fetchone()["s"]) + 1
            self._conn.execute("UPDATE drum_receipts SET status = 'WITHDRAWN' WHERE batch_key = ?", (batch_key,))
            cur = self._conn.execute(
                "INSERT INTO withdrawn_drums (batch_key, generation_id, reason, delta_json, withdrawn_seq) VALUES (?, ?, ?, ?, ?)",
                (batch_key, active_id, reason, json.dumps(delta_payload, sort_keys=True), next_seq),
            )
            return self._row_to_withdrawal(self._conn.execute("SELECT * FROM withdrawn_drums WHERE withdrawal_id = ?", (cur.lastrowid,)).fetchone())
        return self._run_immediate(_op)

    def rollback_to_generation(self, target_generation_id: int, reason: str = "operator_rollback") -> RollbackReceipt:
        """Atomically restore a historical snapshot under a fresh monotonic fence generation."""
        def _op() -> RollbackReceipt:
            active_row = self._active_row()
            if active_row is None:
                raise LedgerNotFoundError("No active generation to roll back from")
            prev_id = int(active_row["generation_id"])
            target_row = self._conn.execute("SELECT * FROM tanning_generations WHERE generation_id = ?", (target_generation_id,)).fetchone()
            if target_row is None:
                raise LedgerNotFoundError(f"Target generation {target_generation_id} not found")
            if target_generation_id > prev_id:
                raise LedgerError(f"Cannot roll forward to {target_generation_id} from {prev_id}")

            rb_gens = tuple(int(r["generation_id"]) for r in self._conn.execute(
                "SELECT generation_id FROM tanning_generations WHERE generation_id > ? AND status != 'ROLLED_BACK' ORDER BY generation_id", (target_generation_id,)
            ).fetchall())
            rb_batches = tuple(str(r["batch_key"]) for r in self._conn.execute(
                "SELECT batch_key FROM drum_receipts WHERE generation_id > ? AND status = 'COMMITTED' ORDER BY committed_seq", (target_generation_id,)
            ).fetchall())
            self._conn.execute("UPDATE tanning_generations SET status = 'ROLLED_BACK' WHERE generation_id > ?", (target_generation_id,))
            self._conn.execute("UPDATE tanning_generations SET status = 'SUPERSEDED' WHERE generation_id = ?", (target_generation_id,))
            self._conn.execute("UPDATE drum_receipts SET status = 'ROLLED_BACK' WHERE generation_id > ? AND status = 'COMMITTED'", (target_generation_id,))

            new_gen, next_seq = self._next_ids()
            self._insert_generation(
                new_gen, prev_id, target_generation_id, target_row["recipe_version"],
                dict(json.loads(target_row["weights_json"]), generation_id=new_gen),
                dict(json.loads(target_row["scale_anchor_json"]), generation_id=new_gen),
                dict(json.loads(target_row["drift_snapshot_json"]), generation_id=new_gen),
                next_seq, f"rollback_to_{target_generation_id}:{reason}",
            )
            new_row = self._conn.execute("SELECT * FROM tanning_generations WHERE generation_id = ?", (new_gen,)).fetchone()
            return RollbackReceipt(target_generation_id, prev_id, self._row_to_generation(new_row), rb_gens, rb_batches)
        return self._run_immediate(_op)

    def create_repair_job(
        self,
        boundary_generation_id: int,
        restore_generation_id: int | None,
        withdrawal_ids: Sequence[int],
        batch_keys: Sequence[str],
        mode: str,
        decision_payload: dict[str, Any],
        status: str = "PENDING",
    ) -> RepairJobRecord:
        """Persist a withdrawal recovery decision (pending until the next commit/rollback)."""
        def _op() -> RepairJobRecord:
            next_seq = int(self._conn.execute("SELECT COALESCE(MAX(created_seq), 0) AS s FROM withdrawal_repairs").fetchone()["s"]) + 1
            cur = self._conn.execute(
                "INSERT INTO withdrawal_repairs (boundary_generation_id, restore_generation_id, "
                "fence_generation_id, withdrawal_ids_json, batch_keys_json, mode, status, decision_json, created_seq) "
                "VALUES (?, ?, NULL, ?, ?, ?, ?, ?, ?)",
                (
                    int(boundary_generation_id),
                    None if restore_generation_id is None else int(restore_generation_id),
                    json.dumps([int(x) for x in withdrawal_ids], sort_keys=True),
                    json.dumps([str(k) for k in batch_keys], sort_keys=True),
                    str(mode), str(status), json.dumps(decision_payload, sort_keys=True), next_seq,
                ),
            )
            row = self._conn.execute("SELECT * FROM withdrawal_repairs WHERE repair_id = ?", (cur.lastrowid,)).fetchone()
            return self._row_to_repair_job(row)
        return self._run_immediate(_op)

    def list_repair_jobs(self, status: str | None = None) -> tuple[RepairJobRecord, ...]:
        with self._lock:
            if status is None:
                rows = self._conn.execute("SELECT * FROM withdrawal_repairs ORDER BY repair_id ASC").fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM withdrawal_repairs WHERE status = ? ORDER BY repair_id ASC", (status,)
                ).fetchall()
            return tuple(self._row_to_repair_job(r) for r in rows)

    def get_pending_repair_jobs(self) -> tuple[RepairJobRecord, ...]:
        """Return PENDING repair jobs in creation order."""
        return self.list_repair_jobs(status="PENDING")

    def mark_repair_jobs_applied(
        self, repair_ids: Sequence[int], fence_generation_id: int, note_payload: dict[str, Any] | None = None
    ) -> None:
        """Mark repair jobs consumed by a resumed commit and bind the corrected fence generation."""
        if not repair_ids:
            return
        def _op() -> None:
            for repair_id in repair_ids:
                if note_payload is not None:
                    row = self._conn.execute("SELECT decision_json FROM withdrawal_repairs WHERE repair_id = ?", (int(repair_id),)).fetchone()
                    payload = json.loads(row["decision_json"]) if row is not None else {}
                    payload["applied_note"] = note_payload
                    self._conn.execute(
                        "UPDATE withdrawal_repairs SET status = 'APPLIED', fence_generation_id = ?, decision_json = ? WHERE repair_id = ?",
                        (int(fence_generation_id), json.dumps(payload, sort_keys=True), int(repair_id)),
                    )
                else:
                    self._conn.execute(
                        "UPDATE withdrawal_repairs SET status = 'APPLIED', fence_generation_id = ? WHERE repair_id = ?",
                        (int(fence_generation_id), int(repair_id)),
                    )
        self._run_immediate(_op)

    def mark_repair_jobs_superseded(self, repair_ids: Sequence[int]) -> None:
        """Mark pending jobs handled by an explicit rollback composition."""
        if not repair_ids:
            return
        def _op() -> None:
            self._conn.executemany(
                "UPDATE withdrawal_repairs SET status = 'SUPERSEDED' WHERE repair_id = ? AND status = 'PENDING'",
                [(int(rid),) for rid in repair_ids],
            )
        self._run_immediate(_op)

    def record_repair_generation(
        self,
        expected_active_generation_id: int,
        recipe_version: str,
        weights_payload: dict[str, Any],
        scale_anchor_payload: dict[str, Any],
        drift_snapshot_payload: dict[str, Any],
        notes: str,
    ) -> GenerationRecord:
        """Persist a corrected lineage generation produced by targeted withdrawal replay."""
        def _op() -> GenerationRecord:
            active_row = self._active_row()
            if active_row is None:
                raise LedgerNotFoundError("Ledger has no active generation for repair")
            active_id = int(active_row["generation_id"])
            if active_id != int(expected_active_generation_id):
                raise StaleGenerationError(
                    f"Expected repair fence {expected_active_generation_id}, active is {active_id}"
                )
            new_gen, next_seq = self._next_ids()
            self._conn.execute("UPDATE tanning_generations SET status = 'SUPERSEDED' WHERE generation_id = ?", (active_id,))
            self._insert_generation(
                new_gen, active_id, None, recipe_version,
                dict(weights_payload, generation_id=new_gen),
                dict(scale_anchor_payload, generation_id=new_gen),
                dict(drift_snapshot_payload, generation_id=new_gen), next_seq, notes,
            )
            row = self._conn.execute("SELECT * FROM tanning_generations WHERE generation_id = ?", (new_gen,)).fetchone()
            return self._row_to_generation(row)
        return self._run_immediate(_op)

    def _active_row(self) -> sqlite3.Row | None:
        return self._conn.execute("SELECT * FROM tanning_generations WHERE status = 'ACTIVE' ORDER BY generation_id DESC LIMIT 1").fetchone()

    def _require_active_id(self, expected_generation_id: int) -> int:
        row = self._active_row()
        if row is None:
            raise LedgerNotFoundError("Ledger has no active generation")
        active_id = int(row["generation_id"])
        if active_id != expected_generation_id:
            raise StaleGenerationError(f"Expected generation {expected_generation_id}, active is {active_id}")
        return active_id

    def _next_ids(self) -> tuple[int, int]:
        row = self._conn.execute("SELECT COALESCE(MAX(generation_id), 0) AS g, COALESCE(MAX(created_seq), 0) AS s FROM tanning_generations").fetchone()
        return (int(row["g"]) + 1, int(row["s"]) + 1)

    def _insert_generation(
        self, gen_id: int, parent_id: int | None, restored_id: int | None, recipe: str,
        weights: dict[str, Any], anchor: dict[str, Any], drift: dict[str, Any], seq: int, notes: str,
    ) -> None:
        self._conn.execute(
            _INSERT_GEN,
            (gen_id, parent_id, restored_id, recipe, int(weights.get("step_index", 0)),
             json.dumps(weights, sort_keys=True), json.dumps(anchor, sort_keys=True), json.dumps(drift, sort_keys=True), seq, notes),
        )

    @staticmethod
    def _row_to_generation(row: sqlite3.Row) -> GenerationRecord:
        return GenerationRecord(
            int(row["generation_id"]),
            None if row["parent_generation_id"] is None else int(row["parent_generation_id"]),
            None if row["restored_from_generation_id"] is None else int(row["restored_from_generation_id"]),
            str(row["recipe_version"]), int(row["step_index"]), json.loads(row["weights_json"]),
            json.loads(row["scale_anchor_json"]), json.loads(row["drift_snapshot_json"]),
            str(row["status"]), int(row["created_seq"]), str(row["notes"]),
        )

    @staticmethod
    def _row_to_receipt(row: sqlite3.Row) -> DrumReceipt:
        return DrumReceipt(
            str(row["batch_key"]), int(row["generation_id"]), str(row["payload_digest"]),
            int(row["sample_count"]), json.loads(row["summary_json"]), str(row["status"]), int(row["committed_seq"]),
        )

    @staticmethod
    def _row_to_withdrawal(row: sqlite3.Row) -> WithdrawalRecord:
        return WithdrawalRecord(
            int(row["withdrawal_id"]), str(row["batch_key"]), int(row["generation_id"]),
            str(row["reason"]), json.loads(row["delta_json"]), int(row["withdrawn_seq"]),
        )

    @staticmethod
    def _row_to_repair_job(row: sqlite3.Row) -> RepairJobRecord:
        return RepairJobRecord(
            int(row["repair_id"]), int(row["boundary_generation_id"]),
            None if row["restore_generation_id"] is None else int(row["restore_generation_id"]),
            None if row["fence_generation_id"] is None else int(row["fence_generation_id"]),
            tuple(int(x) for x in json.loads(row["withdrawal_ids_json"])),
            tuple(str(k) for k in json.loads(row["batch_keys_json"])),
            str(row["mode"]), str(row["status"]), json.loads(row["decision_json"]),
            int(row["created_seq"]),
        )

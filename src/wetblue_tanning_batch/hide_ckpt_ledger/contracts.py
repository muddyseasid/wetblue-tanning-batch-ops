"""Contracts for SQLite WAL tanning generations, drum receipts, and withdrawals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class LedgerError(RuntimeError):
    """Base error for checkpoint ledger persistence and locking failures."""


class StaleGenerationError(LedgerError):
    """Raised when a commit or withdrawal references a superseded generation ID."""


class BatchIdempotencyConflictError(LedgerError):
    """Raised when a batch_key is re-submitted with a different payload digest."""


class LedgerNotFoundError(LedgerError):
    """Raised when a requested generation or batch key does not exist."""


@dataclass(frozen=True)
class GenerationRecord:
    """Persisted checkpoint snapshot for one fenced training generation."""

    generation_id: int
    parent_generation_id: int | None
    restored_from_generation_id: int | None
    recipe_version: str
    step_index: int
    weights_payload: dict[str, Any]
    scale_anchor_payload: dict[str, Any]
    drift_snapshot_payload: dict[str, Any]
    status: str
    created_seq: int
    notes: str


@dataclass(frozen=True)
class DrumReceipt:
    """Idempotent persistence receipt for one committed drum telemetry batch."""

    batch_key: str
    generation_id: int
    payload_digest: str
    sample_count: int
    summary_payload: dict[str, Any]
    status: str
    committed_seq: int


@dataclass(frozen=True)
class WithdrawalRecord:
    """Audit row for a late drum batch withdrawn from the ledger."""

    withdrawal_id: int
    batch_key: str
    generation_id: int
    reason: str
    delta_payload: dict[str, Any]
    withdrawn_seq: int


@dataclass(frozen=True)
class CommitReceipt:
    """Outcome of committing or idempotently replaying a drum batch."""

    receipt: DrumReceipt
    generation: GenerationRecord
    replayed: bool


@dataclass(frozen=True)
class RollbackReceipt:
    """Outcome of atomically rolling back to a historical generation."""

    target_generation_id: int
    previous_generation_id: int
    new_active_generation: GenerationRecord
    rolled_back_generations: tuple[int, ...]
    rolled_back_batch_keys: tuple[str, ...]


@dataclass(frozen=True)
class RepairJobRecord:
    """Persistent withdrawal-repair decision and its eventual fence generation."""

    repair_id: int
    boundary_generation_id: int
    restore_generation_id: int | None
    fence_generation_id: int | None
    withdrawal_ids: tuple[int, ...]
    batch_keys: tuple[str, ...]
    mode: str
    status: str
    decision_payload: dict[str, Any]
    created_seq: int

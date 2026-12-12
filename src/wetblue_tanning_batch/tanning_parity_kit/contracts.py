"""Contracts for six-mode parity checks, fault replay, and memory benchmarks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ParityModeResult:
    """Quantized outputs captured from one execution mode."""

    mode: str
    accepted_count: int
    microbatches_merged: int
    shrink_temp_mean: str
    channel_means: dict[str, str]
    weights: dict[str, str]
    bias: str
    drift_score: str
    drum_weights: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SixModeParityReport:
    """Comparison across single, micro, full, shuffled, sharded, and padded modes."""

    seed: int
    item_count: int
    all_modes_match: bool
    max_abs_diff: str
    reference_mode: str
    modes: tuple[ParityModeResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "item_count": self.item_count,
            "all_modes_match": self.all_modes_match,
            "max_abs_diff": self.max_abs_diff,
            "reference_mode": self.reference_mode,
            "modes": [item.to_dict() for item in self.modes],
        }


@dataclass(frozen=True)
class FaultReplayReport:
    """End-to-end fault-replay summary covering parity, idempotency, withdrawal, and rollback."""

    six_mode_parity_ok: bool
    offset_shift_invariant: bool
    idempotent_replay_ok: bool
    conflict_rejected: bool
    late_withdrawal_exact: bool
    rollback_fenced_stale_writer: bool
    rollback_wiped_staged_gradients: bool
    wiped_staged_microbatches: int
    all_checks_passed: bool
    details: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BenchMetrics:
    """Throughput, tail latency, and tracemalloc peak memory benchmark output."""

    items: int
    batches: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_latency_ms: float
    peak_memory_kib: float
    kib_per_1k_items: float
    final_digest: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

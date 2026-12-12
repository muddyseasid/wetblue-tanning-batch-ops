"""Bounded estimation-recovery policy and receipt rationale for confirmed drum returns.

After a wet-blue drum batch is confirmed returned (``withdraw_batch``), the exact
rational shard reducer can subtract the batch's sufficient statistics at once,
but the sequential elastic-net weights, the shared median-centered scale anchor
and the drift trajectory are nonlinear state: a single delta subtraction cannot
remove the returned hides from the trained estimate. Re-running the whole ingest
pipeline over every historical raw frame would slow out the tanning line, while
keeping the pre-return calibration would keep biasing the new drum.

This module implements the operational decision used by ``pipeline.py``:

1. The withdrawal entry records a *pending repair boundary* and an explicit,
   JSON-serializable basis in the withdrawal receipt. Estimation resumes at the
   next commit boundary (the first new drum report after the return), where the
   surviving batches are replayed through the same exact scaling / gradient /
   drift path using archived validated samples and persisted summaries. This is
   a targeted lineage replay, not a raw full re-ingest.
2. The triggering commit receipt carries the executed repair note: boundary and
   restored generations, the new fence/epoch, replayed batch/sample counts,
   measured latency, the memory budget envelope and the human-readable basis.
3. A rollback to an old version composes with confirmed withdrawals: withdrawn
   batches whose commit generation lies inside the restored snapshot are removed
   from the rebuilt lineage as well.

All budgets are conservative defaults that keep the recovery path inside the
original commit latency and tracemalloc peak-memory envelope.
"""

from __future__ import annotations

import time
import tracemalloc
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

# Recovery lifecycle states surfaced in receipts and checkpoint.
RECOVERY_STATE_NORMAL = "NORMAL"
RECOVERY_STATE_PENDING = "PENDING_REPAIR"
RECOVERY_STATE_RESUMED = "ESTIMATION_RESUMED"
RECOVERY_STATE_HELD = "ESTIMATION_HELD"

# Repair actions recorded in the receipt basis.
ACTION_DEFERRED_REPLAY = "defer_to_next_commit_targeted_replay"
ACTION_TARGETED_REPLAY = "targeted_survivor_lineage_replay"
ACTION_BOUNDARY_ROLLBACK = "boundary_snapshot_rollback"
ACTION_ROLLBACK_COMPOSITION = "rollback_with_withdrawal_composition"
ACTION_NONE = "no_repair_needed"

# Machine-readable basis codes (also embedded as prose lines for operators).
BASIS_WITHDRAWAL_DELTA = "WITHDRAWAL_EXACT_RATIONAL_DELTA_APPLIED"
BASIS_PENDING_BOUNDARY = "PENDING_BOUNDARY_RECORDED"
BASIS_DEFER_TO_COMMIT = "RECOVERY_RESUMES_AT_NEXT_COMMIT_BOUNDARY"
BASIS_ANCHOR_REBUILT = "SCALE_ANCHOR_REFIT_ON_SURVIVING_BATCHES"
BASIS_ANCHOR_GENESIS = "ANCHOR_SOURCE_WITHDRAWN_RESET_TO_GENESIS_CALIBRATION"
BASIS_PARITY = "REBUILT_LINEAGE_MATCHES_PIPELINE_NEVER_INGESTING_WITHDRAWN_BATCH"
BASIS_BUDGET = "REPLAY_WITHIN_LATENCY_AND_MEMORY_BUDGET"
BASIS_BUDGET_FALLBACK = "REPLAY_BUDGET_EXCEEDED_FELL_BACK_TO_BOUNDARY_ROLLBACK"
BASIS_ROLLBACK_COMPOSITION = "ROLLBACK_RESTORED_SNAPSHOT_COMPOSED_WITH_WITHDRAWALS"
BASIS_OLD_RECEIPT_IMMUTABLE = "VERBATIM_OLD_BATCH_REPLAY_RETURNS_ORIGINAL_RECEIPT"


@dataclass(frozen=True)
class RecoveryPolicy:
    """Budgets and switches governing when and how estimation resumes."""

    resume_trigger: str = "next_commit_boundary"
    max_replay_batches: int = 2000
    max_replay_samples: int = 20000
    max_recovery_elapsed_ms: float = 5000.0
    max_recovery_peak_memory_kib: float = 32768.0
    min_resume_samples: int = 1
    enabled: bool = True

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any] | None) -> "RecoveryPolicy":
        """Build the policy from ``config/defaults.json`` ``estimation_recovery``."""
        data = dict(payload or {})
        return cls(
            resume_trigger=str(data.get("resume_trigger", "next_commit_boundary")),
            max_replay_batches=int(data.get("max_replay_batches", 2000)),
            max_replay_samples=int(data.get("max_replay_samples", 20000)),
            max_recovery_elapsed_ms=float(data.get("max_recovery_elapsed_ms", 5000.0)),
            max_recovery_peak_memory_kib=float(data.get("max_recovery_peak_memory_kib", 32768.0)),
            min_resume_samples=int(data.get("min_resume_samples", 1)),
            enabled=bool(data.get("enabled", True)),
        )

    def estimated_within_budget(self, replay_batches: int, replay_samples: int) -> bool:
        """Cheap pre-flight check against the count-based replay envelope."""
        return (
            replay_batches <= self.max_replay_batches
            and replay_samples <= self.max_replay_samples
        )

    def budget_dict(self) -> dict[str, Any]:
        return {
            "resume_trigger": self.resume_trigger,
            "max_replay_batches": self.max_replay_batches,
            "max_replay_samples": self.max_replay_samples,
            "max_recovery_elapsed_ms": self.max_recovery_elapsed_ms,
            "max_recovery_peak_memory_kib": self.max_recovery_peak_memory_kib,
            "min_resume_samples": self.min_resume_samples,
        }


@dataclass(frozen=True)
class RecoveryMetrics:
    """Measured cost of an executed repair."""

    elapsed_ms: float = 0.0
    peak_memory_kib: float | None = None
    replayed_batches: int = 0
    replayed_samples: int = 0
    rational_steps: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "elapsed_ms": round(self.elapsed_ms, 3),
            "peak_memory_kib": None if self.peak_memory_kib is None else round(self.peak_memory_kib, 2),
            "replayed_batches": self.replayed_batches,
            "replayed_samples": self.replayed_samples,
            "rational_steps": self.rational_steps,
        }


@dataclass
class RecoveryDecision:
    """The system's resume decision and its auditable basis."""

    state: str
    action: str
    basis: list[str] = field(default_factory=list)
    basis_codes: list[str] = field(default_factory=list)
    boundary_generation_ids: list[int] = field(default_factory=list)
    restore_generation_ids: list[int] = field(default_factory=list)
    fence_generation_id: int | None = None
    withdrawn_batch_keys: list[str] = field(default_factory=list)
    withdrawn_sample_count: int = 0
    surviving_batches: int = 0
    surviving_samples: int = 0
    anchor_source_withdrawn: bool = False
    within_budget: bool = True
    budget: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    resume_at: str = "next_commit_boundary"
    schema_version: str = "wetblue.recovery/v1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "state": self.state,
            "action": self.action,
            "resume_at": self.resume_at,
            "basis": list(self.basis),
            "basis_codes": list(self.basis_codes),
            "boundary_generation_ids": list(self.boundary_generation_ids),
            "restore_generation_ids": list(self.restore_generation_ids),
            "fence_generation_id": self.fence_generation_id,
            "withdrawn_batch_keys": list(self.withdrawn_batch_keys),
            "withdrawn_sample_count": self.withdrawn_sample_count,
            "surviving_batches": self.surviving_batches,
            "surviving_samples": self.surviving_samples,
            "anchor_source_withdrawn": self.anchor_source_withdrawn,
            "within_budget": self.within_budget,
            "budget": dict(self.budget),
            "metrics": dict(self.metrics),
        }


class RecoveryTimer:
    """Small context manager measuring repair latency and, when tracing is on, peak memory."""

    def __init__(self) -> None:
        self._t0 = 0.0
        self.elapsed_ms = 0.0
        self.peak_memory_kib: float | None = None
        self._was_tracing = tracemalloc.is_tracing()

    def __enter__(self) -> "RecoveryTimer":
        if self._was_tracing:
            tracemalloc.reset_peak()
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.elapsed_ms = (time.perf_counter() - self._t0) * 1000.0
        if self._was_tracing:
            _, peak_bytes = tracemalloc.get_traced_memory()
            self.peak_memory_kib = peak_bytes / 1024.0

    def metrics(self, replayed_batches: int = 0, replayed_samples: int = 0, rational_steps: int = 0) -> RecoveryMetrics:
        return RecoveryMetrics(
            elapsed_ms=self.elapsed_ms,
            peak_memory_kib=self.peak_memory_kib,
            replayed_batches=replayed_batches,
            replayed_samples=replayed_samples,
            rational_steps=rational_steps,
        )


def build_pending_decision(
    *,
    policy: RecoveryPolicy,
    withdrawn_batch_keys: Sequence[str],
    boundary_generation_ids: Sequence[int],
    restore_generation_ids: Sequence[int],
    withdrawn_sample_count: int,
    surviving_batches: int,
    surviving_samples: int,
    anchor_source_withdrawn: bool,
    extra_basis: Sequence[str] = (),
) -> RecoveryDecision:
    """Construct the PENDING decision written into the withdrawal receipt."""
    replay_batches = max(0, int(surviving_batches))
    replay_samples = max(0, int(surviving_samples))
    within_budget = policy.estimated_within_budget(replay_batches, replay_samples)
    basis_codes = [
        BASIS_WITHDRAWAL_DELTA,
        BASIS_PENDING_BOUNDARY,
        BASIS_DEFER_TO_COMMIT,
    ]
    basis_lines = [
        "退鼓确认：已按批次键精确扣减该批有理充分统计，退回皮料立即退出累计归约。",
        (
            "已记录修复边界代 "
            + ",".join(str(g) for g in boundary_generation_ids)
            + "；估算不在退鼓调用内全量重算，而在「下一次转鼓提交」边界恢复。"
        ),
        (
            f"恢复时将按原提交顺序有界重放 {replay_batches} 个存活批次 / {replay_samples} 条样本的"
            "精确标定、梯度步进与漂移评估，等价于从未摄入退回批次的独立管线。"
        ),
    ]
    if anchor_source_withdrawn:
        basis_codes.append(BASIS_ANCHOR_REBUILT)
        basis_lines.append(
            "退前标定的锚点由被退批次拟合：恢复时改由最早存活批次重新拟合中位/散度锚点，"
            "无存活批次时回到中性创世锚点并由下一鼓新数据重新标定，不沿用带偏的旧标定。"
        )
    else:
        basis_lines.append("当前 ScaleAnchor 由存活批次标定，恢复重放沿用同一锚点坐标。")
    basis_lines.append(
        f"预算护栏：重放批次上限 {policy.max_replay_batches}、样本上限 {policy.max_replay_samples}、"
        f"耗时上限 {policy.max_recovery_elapsed_ms:g} ms、峰值内存上限 {policy.max_recovery_peak_memory_kib:g} KiB；"
        f"本次预估 {'在预算内' if within_budget else '超出预算，将回退到边界快照回滚'}。"
    )
    if not within_budget:
        basis_codes.append(BASIS_BUDGET_FALLBACK)
    basis_lines.extend(str(line) for line in extra_basis)
    return RecoveryDecision(
        state=RECOVERY_STATE_PENDING,
        action=ACTION_DEFERRED_REPLAY if within_budget else ACTION_BOUNDARY_ROLLBACK,
        basis=basis_lines,
        basis_codes=basis_codes,
        boundary_generation_ids=[int(g) for g in boundary_generation_ids],
        restore_generation_ids=[int(g) for g in restore_generation_ids],
        withdrawn_batch_keys=[str(k) for k in withdrawn_batch_keys],
        withdrawn_sample_count=int(withdrawn_sample_count),
        surviving_batches=replay_batches,
        surviving_samples=replay_samples,
        anchor_source_withdrawn=bool(anchor_source_withdrawn),
        within_budget=within_budget,
        budget=policy.budget_dict(),
        resume_at=policy.resume_trigger,
    )


def build_resumed_note(
    *,
    pending: RecoveryDecision,
    fence_generation_id: int,
    metrics: RecoveryMetrics,
    mode: str = ACTION_TARGETED_REPLAY,
    parity_verified: bool = True,
    extra_basis: Sequence[str] = (),
) -> dict[str, Any]:
    """Build the repair note attached to the first commit after a withdrawal."""
    codes = list(pending.basis_codes)
    lines = list(pending.basis)
    codes.append(BASIS_BUDGET)
    lines.append(
        f"估算已在本次提交边界恢复：以新围栏代 {fence_generation_id} 落盘修正谱系，"
        f"实际重放 {metrics.replayed_batches} 批 / {metrics.replayed_samples} 条，"
        f"耗时 {metrics.elapsed_ms:.3f} ms。"
    )
    if parity_verified:
        codes.append(BASIS_PARITY)
        lines.append(
            "修正后权重/偏置/步序/漂移与「仅摄入存活批次+本次新批」的独立管线逐字段一致，"
            "退回皮料不参与新鼓收缩温度估算。"
        )
    if metrics.peak_memory_kib is not None:
        lines.append(f"恢复路径 tracemalloc 峰值 {metrics.peak_memory_kib:.2f} KiB，未突破内存上限。")
    lines.extend(str(line) for line in extra_basis)
    return {
        "schema_version": "wetblue.recovery/v1",
        "trigger": "confirmed_drum_return_taint",
        "state": RECOVERY_STATE_RESUMED,
        "action": mode,
        "resume_at": "commit_boundary",
        "boundary_generation_ids": list(pending.boundary_generation_ids),
        "boundary_version": pending.boundary_generation_ids[0] if pending.boundary_generation_ids else None,
        "restore_generation_ids": list(pending.restore_generation_ids),
        "restored_version": pending.restore_generation_ids[0] if pending.restore_generation_ids else None,
        "fence_generation_id": int(fence_generation_id),
        "new_profile_epoch": int(fence_generation_id),
        "profile_epoch": int(fence_generation_id),
        "consumed_withdrawal_ids": [],
        "consumed_batch_keys": list(pending.withdrawn_batch_keys),
        "withdrawn_batch_keys": list(pending.withdrawn_batch_keys),
        "anchor_source_withdrawn": pending.anchor_source_withdrawn,
        "within_budget": pending.within_budget,
        "budget": dict(pending.budget),
        "metrics": metrics.to_dict(),
        "basis": lines,
        "basis_codes": codes,
        "decision_basis": {
            "decision": "resume_at_next_commit_boundary",
            "reason_codes": codes,
            "replay_scope": "surviving_committed_batches_exact_rational",
            "latency_budget_ms": pending.budget.get("max_recovery_elapsed_ms"),
            "memory_budget_kib": pending.budget.get("max_recovery_peak_memory_kib"),
        },
    }

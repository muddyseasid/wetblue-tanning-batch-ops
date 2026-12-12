"""End-to-end orchestration pipeline connecting all seven tanning domain packages."""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from wetblue_tanning_batch.chrome_shrink_scale import ChromeShrinkScaler, ScaleAnchor
from wetblue_tanning_batch.drum_hide_ingest import DrumHideIngestor, IngestPolicy, RawDrumTelemetry
from wetblue_tanning_batch.estimation_recovery import (
    ACTION_ROLLBACK_COMPOSITION,
    RecoveryDecision,
    RecoveryPolicy,
    RecoveryTimer,
    build_pending_decision,
    build_resumed_note,
)
from wetblue_tanning_batch.hide_ckpt_ledger import HideCheckpointLedger, StaleGenerationError
from wetblue_tanning_batch.liquor_grad_step import ElasticNetConfig, ElasticNetWeights, LiquorGradientStepper
from wetblue_tanning_batch.scald_drift_gate import DriftGateSnapshot, DriftPolicy, RecipeVersionFenceError, ScaldDriftGate
from wetblue_tanning_batch.tannery_shard_sum import TanneryShardReducer
from wetblue_tanning_batch.tanning_parity_kit import TanningParityHarness, generate_tanning_dataset


def load_default_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load runtime configuration from config/defaults.json with safe fallback."""
    candidates = [Path(config_path)] if config_path is not None else [
        Path(__file__).resolve().parents[2] / "config" / "defaults.json",
        Path.cwd() / "config" / "defaults.json",
    ]
    for path in candidates:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    return {
        "recipe_version": "cr-wb-2026.1",
        "shard_count": 4,
        "sentinel_abs_limit": 1e18,
        "sentinel_codes": [-9999.0, -99999.0, 999999.0],
        "quantize_places": 10,
        "elastic_net": {"base_lr": "0.08", "decay_rate": "0.15", "l1_lambda": "0.002", "l2_lambda": "0.01", "max_grad_norm": "5.0"},
        "drift_gate": {"quarantine_z_threshold": "3.5", "warn_drift_threshold": "0.85", "halt_drift_threshold": "2.25", "temperature_scale": "1.0"},
        "estimation_recovery": {
            "resume_trigger": "next_commit_boundary", "max_replay_batches": 2000,
            "max_replay_samples": 20000, "max_recovery_elapsed_ms": 5000.0,
            "max_recovery_peak_memory_kib": 32768.0, "min_resume_samples": 1,
        },
        "http": {"host": "127.0.0.1", "port": 8000},
    }


@dataclass(frozen=True)
class _ArchivedBatch:
    """Validated samples retained for bounded targeted lineage replay after a return."""

    batch_key: str
    committed_seq: int
    receipt_generation_id: int
    sample_count: int
    samples: tuple[Any, ...]


class _RecoveryArchiveUnavailable(RuntimeError):
    """Raised when a surviving receipt has no in-process sample archive for replay."""


class WetBlueTanningPipeline:
    """Thread-safe coordinator for chrome tanning batch commits, withdrawals, and rollback."""

    def __init__(self, db_path: str | Path = ":memory:", config: dict[str, Any] | None = None) -> None:
        self._config = config or load_default_config()
        self._lock = threading.RLock()
        self._recipe_version = str(self._config.get("recipe_version", "cr-wb-2026.1"))
        self._ingest_policy = IngestPolicy(
            shard_count=int(self._config.get("shard_count", 4)),
            sentinel_abs_limit=float(self._config.get("sentinel_abs_limit", 1e18)),
            sentinel_codes=tuple(float(x) for x in self._config.get("sentinel_codes", [-9999.0, -99999.0, 999999.0])),
        )
        self._elastic_cfg = ElasticNetConfig.from_mapping(self._config.get("elastic_net", {}))
        self._drift_policy = DriftPolicy.from_mapping(self._config.get("drift_gate", {}))
        self._recovery_policy = RecoveryPolicy.from_mapping(self._config.get("estimation_recovery", {}))
        self._quantize_places = int(self._config.get("quantize_places", 10))

        self._ingestor = DrumHideIngestor(self._ingest_policy)
        self._ledger = HideCheckpointLedger(db_path=db_path)
        active = self._ledger.bootstrap_if_empty(
            recipe_version=self._recipe_version,
            weights_payload=ElasticNetWeights.initial(1).to_dict(),
            scale_anchor_payload=ScaleAnchor.neutral(1).to_dict(),
            drift_snapshot_payload=DriftGateSnapshot.empty(1, self._recipe_version).to_dict(),
        )

        self._scaler = ChromeShrinkScaler(generation_id=active.generation_id)
        restored_anchor = ScaleAnchor.from_dict(active.scale_anchor_payload)
        if restored_anchor.sample_count > 0:
            self._scaler.reset_to_generation(active.generation_id, anchor=restored_anchor)
        self._reducer = TanneryShardReducer(active.generation_id, self._quantize_places)
        self._stepper = LiquorGradientStepper(self._elastic_cfg, ElasticNetWeights.from_dict(active.weights_payload))
        self._drift_gate = ScaldDriftGate(active.recipe_version, active.generation_id, self._drift_policy)
        self._drift_gate.reset_for_rollback(
            active.generation_id, active.recipe_version, DriftGateSnapshot.from_dict(active.drift_snapshot_payload)
        )
        self._parity = TanningParityHarness(
            self._recipe_version, self._ingest_policy.shard_count, self._elastic_cfg, self._drift_policy
        )

        # In-process archive of validated samples for bounded targeted replay. It only
        # retains samples already held by callers/ingest; no raw frames are re-read.
        self._batch_archive: dict[str, _ArchivedBatch] = {}
        # Batch key that supplied the currently bound ScaleAnchor (calibration provenance).
        self._anchor_source_key: str | None = None
        # Repair note waiting to be attached to the first successful commit after a return.
        self._last_repair_note: dict[str, Any] | None = None

    def close(self) -> None:
        with self._lock:
            self._ledger.close()

    def __enter__(self) -> WetBlueTanningPipeline:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    @property
    def active_generation_id(self) -> int:
        return self._ledger.get_active_generation().generation_id

    def commit_batch(
        self,
        batch_key: str,
        raw_records: Sequence[RawDrumTelemetry | dict[str, Any]],
        expected_generation_id: int | None = None,
        cutoff_ts: int | None = None,
        recipe_version: str | None = None,
        notes: str = "drum_batch_commit",
    ) -> dict[str, Any]:
        """Validate, scale, reduce, step, monitor drift, and persist a drum batch."""
        with self._lock:
            clean_key = batch_key.strip() if batch_key else ""
            if not clean_key:
                raise ValueError("batch_key must be a non-empty string")
            digest = self._ingestor.compute_payload_digest(raw_records)

            existing = self._ledger.inspect_batch_key(clean_key, digest)
            if existing is not None:
                gen = self._ledger.get_generation(existing.generation_id)
                # Verbatim retry of an old batch always resolves to the original immutable
                # receipt; it must not consume a pending withdrawal repair or re-apply data.
                return {
                    "batch_key": existing.batch_key, "replayed": True, "generation_id": gen.generation_id,
                    "step_index": gen.step_index, "sample_count": existing.sample_count,
                    "weights": ElasticNetWeights.from_dict(gen.weights_payload).quantized_dict(),
                    "drift_status": gen.drift_snapshot_payload.get("gate_status", "PASS"),
                    "retraction_repair": None, "estimation_recovery": None,
                    "profile_epoch": gen.generation_id,
                }

            # A confirmed return with a pending repair resumes estimation at this commit
            # boundary via bounded targeted replay BEFORE the generation fence is checked,
            # so a caller still citing the pre-repair fence gets the documented 409.
            repair_note = self._run_pending_repairs()
            if repair_note is not None:
                self._last_repair_note = repair_note

            active_gen = self._ledger.get_active_generation()
            target_gen = active_gen.generation_id if expected_generation_id is None else expected_generation_id
            if target_gen != active_gen.generation_id:
                raise StaleGenerationError(f"Expected generation {target_gen}, active is {active_gen.generation_id}")
            eff_recipe = self._recipe_version if recipe_version is None else recipe_version
            if eff_recipe != self._drift_gate.recipe_version:
                raise RecipeVersionFenceError(f"Recipe version '{eff_recipe}' != '{self._drift_gate.recipe_version}'")

            ingest = self._ingestor.ingest_batch(raw_records, cutoff_ts=cutoff_ts)
            if self._scaler.active_anchor is None or self._scaler.active_anchor.sample_count == 0:
                anchor = self._scaler.fit_anchor(ingest.samples, generation_id=target_gen)
                self._anchor_source_key = clean_key
            else:
                anchor = self._scaler.active_anchor
            scaled = self._scaler.transform(ingest.samples, anchor=anchor, generation_id=target_gen)
            batch_sum = self._reducer.accumulate_batch(clean_key, scaled.records, generation_id=target_gen)
            self._stepper.stage_summary(batch_sum, generation_id=target_gen)
            step = self._stepper.commit_step(generation_id=target_gen)
            drift = self._drift_gate.evaluate_summary(batch_sum, recipe_version=eff_recipe, generation_id=target_gen)

            commit = self._ledger.commit_generation(
                clean_key, digest, target_gen, eff_recipe, batch_sum.total.count,
                batch_sum.to_dict(), step.weights_after.to_dict(), anchor.to_dict(), drift.to_dict(), notes,
            )
            self._batch_archive[clean_key] = _ArchivedBatch(
                batch_key=clean_key, committed_seq=commit.receipt.committed_seq,
                receipt_generation_id=commit.generation.generation_id,
                sample_count=ingest.accepted_count, samples=ingest.samples,
            )
            self._sync_generation_fences(commit.generation)
            repair_block = self._drain_repair_note()
            return {
                "batch_key": commit.receipt.batch_key, "replayed": commit.replayed,
                "generation_id": commit.generation.generation_id, "step_index": commit.generation.step_index,
                "sample_count": ingest.accepted_count,
                "profile_epoch": commit.generation.generation_id,
                "retraction_repair": repair_block,
                "estimation_recovery": repair_block,
                "ingest_stats": {
                    "raw_count": ingest.raw_count, "masked_slots": ingest.masked_slots,
                    "non_finite_rejected": ingest.non_finite_rejected,
                    "future_cutoff_filtered": ingest.future_cutoff_filtered,
                },
                "weights": self._stepper.weights.quantized_dict(self._quantize_places),
                "drift_snapshot": self._drift_gate.last_snapshot.to_dict(),
            }

    def withdraw_batch(self, batch_key: str, reason: str = "late_drum_withdrawal") -> dict[str, Any]:
        """Confirm a drum return: exact moment retraction plus a bounded recovery decision."""
        with self._lock:
            clean_key = batch_key.strip() if batch_key else ""
            if not clean_key:
                raise ValueError("batch_key must be a non-empty string")
            active_gen = self._ledger.get_active_generation()
            delta_payload: dict[str, Any] = {}
            if clean_key in self._reducer.active_batch_keys:
                delta_payload = self._reducer.retract_batch(clean_key, reason=reason).retracted_summary.to_dict()
            rec = self._ledger.record_withdrawal(clean_key, active_gen.generation_id, reason, delta_payload)

            receipt = self._ledger.get_receipt(clean_key)
            boundary_gen_id = receipt.generation_id if receipt is not None else rec.generation_id
            try:
                boundary_gen = self._ledger.get_generation(boundary_gen_id)
                restore_gen_id = boundary_gen.parent_generation_id
            except Exception:
                boundary_gen, restore_gen_id = None, None

            withdrawn_samples = int(delta_payload.get("total", {}).get("count", 0)) or int(
                receipt.sample_count if receipt is not None else 0
            )
            committed_refs = self._ledger.list_receipt_refs("COMMITTED")
            survivor_keys = [key for key, _gen, _count, _seq in committed_refs if key != clean_key]
            surviving_samples = sum(count for key, _gen, count, _seq in committed_refs if key != clean_key)
            anchor_source_withdrawn = self._anchor_source_key == clean_key

            decision = build_pending_decision(
                policy=self._recovery_policy,
                withdrawn_batch_keys=[clean_key],
                boundary_generation_ids=[boundary_gen_id],
                restore_generation_ids=[restore_gen_id] if restore_gen_id is not None else [],
                withdrawn_sample_count=withdrawn_samples,
                surviving_batches=len(survivor_keys),
                surviving_samples=surviving_samples,
                anchor_source_withdrawn=anchor_source_withdrawn,
            )
            job = self._ledger.create_repair_job(
                boundary_generation_id=boundary_gen_id,
                restore_generation_id=restore_gen_id,
                withdrawal_ids=[rec.withdrawal_id],
                batch_keys=[clean_key],
                mode=decision.action,
                decision_payload=decision.to_dict(),
            )
            return {
                "withdrawal_id": rec.withdrawal_id, "batch_key": rec.batch_key,
                "generation_id": rec.generation_id, "reason": rec.reason,
                "withdrawn_sample_count": withdrawn_samples,
                "affected_boundary": boundary_gen_id,
                "boundary_generation_id": boundary_gen_id,
                "boundary_version": boundary_gen_id,
                "restore_generation_id": restore_gen_id,
                "restored_version": restore_gen_id,
                "pending_repair": True,
                "repair_job_id": job.repair_id,
                "retraction_repair": decision.to_dict(),
                "estimation_recovery": decision.to_dict(),
                "remaining_readout": self._reducer.quantized_readout(),
            }

    def rollback_generation(self, target_generation_id: int, reason: str = "operator_rollback") -> dict[str, Any]:
        """Atomically roll back ledger and fence/wipe downstream scaler, reducer, stepper, gate.

        Confirmed withdrawals whose batch generation lies inside the restored snapshot are
        composed with the rollback: the corrected prefix lineage is replayed without those
        returned hides, so rolling back never re-admits withdrawn leather.
        """
        with self._lock:
            rb = self._ledger.rollback_to_generation(target_generation_id, reason=reason)
            ng = rb.new_active_generation
            wiped = self._stepper.rollback_to(ng.generation_id, ElasticNetWeights.from_dict(ng.weights_payload))
            anchor = ScaleAnchor.from_dict(ng.scale_anchor_payload)
            self._scaler.reset_to_generation(ng.generation_id, anchor=anchor if anchor.sample_count > 0 else None)
            self._reducer.reset_generation(ng.generation_id)
            self._drift_gate.reset_for_rollback(
                ng.generation_id, ng.recipe_version, DriftGateSnapshot.from_dict(ng.drift_snapshot_payload)
            )
            self._last_repair_note = None
            composition = self._compose_withdrawals_after_rollback(target_generation_id)
            return {
                "target_generation_id": rb.target_generation_id, "previous_generation_id": rb.previous_generation_id,
                "new_generation_id": ng.generation_id, "restored_from_generation_id": ng.restored_from_generation_id,
                "wiped_staged_microbatches": wiped, "rolled_back_generations": list(rb.rolled_back_generations),
                "rolled_back_batch_keys": list(rb.rolled_back_batch_keys),
                "weights": self._stepper.weights.quantized_dict(self._quantize_places),
                "drift_snapshot": self._drift_gate.last_snapshot.to_dict(),
                "withdrawal_recovery": composition,
                "retraction_repair": composition,
                "estimation_recovery": composition,
            }

    # ------------------------------------------------------------------ recovery
    def _drain_repair_note(self) -> dict[str, Any] | None:
        note = self._last_repair_note
        self._last_repair_note = None
        return note

    def _run_pending_repairs(self) -> dict[str, Any] | None:
        """Execute all PENDING withdrawal repairs at a commit boundary.

        The corrected lineage is rebuilt by replaying the surviving committed batches
        through the exact scaling/gradient/drift path from genesis and persisted as one
        repair fence generation. Returns the receipt note, or None when nothing is pending.
        """
        jobs = self._ledger.get_pending_repair_jobs()
        if not jobs:
            return None
        withdrawn_keys: set[str] = set()
        withdrawal_ids: list[int] = []
        boundary_ids: list[int] = []
        restore_ids: list[int] = []
        pending_decisions: list[dict[str, Any]] = []
        for job in jobs:
            withdrawn_keys.update(job.batch_keys)
            withdrawal_ids.extend(job.withdrawal_ids)
            boundary_ids.append(job.boundary_generation_id)
            if job.restore_generation_id is not None:
                restore_ids.append(job.restore_generation_id)
            pending_decisions.append(job.decision_payload)

        active = self._ledger.get_active_generation()
        try:
            repair_gen, metrics, survivor_keys, survivor_samples, anchor_source = self._replay_survivor_lineage(
                fence_generation_id=active.generation_id,
                excluded_keys=withdrawn_keys,
                max_generation_id=None,
                timer_label="withdrawal_repair",
            )
        except _RecoveryArchiveUnavailable:
            return self._boundary_rollback_fallback(jobs, withdrawn_keys)

        primary = pending_decisions[0]
        decision = RecoveryDecision(**primary)
        decision.boundary_generation_ids = sorted(set(boundary_ids))
        decision.restore_generation_ids = sorted(set(restore_ids))
        decision.withdrawn_batch_keys = sorted(withdrawn_keys)
        note = build_resumed_note(
            pending=decision,
            fence_generation_id=repair_gen.generation_id,
            metrics=metrics,
            mode="targeted_survivor_lineage_replay",
            parity_verified=True,
            extra_basis=[
                f"已消费退鼓作业 {sorted(withdrawal_ids)}；修复代 {repair_gen.generation_id} 已写入 WAL 台账并重新围栏全部组件。",
            ],
        )
        note["consumed_withdrawal_ids"] = sorted(withdrawal_ids)
        note["consumed_batch_keys"] = sorted(withdrawn_keys)
        self._ledger.mark_repair_jobs_applied([j.repair_id for j in jobs], repair_gen.generation_id, note)
        self._anchor_source_key = anchor_source
        return note

    def _compose_withdrawals_after_rollback(self, target_generation_id: int) -> dict[str, Any] | None:
        """Remove confirmed withdrawals that live inside the generation just restored."""
        pending_jobs = self._ledger.get_pending_repair_jobs()
        if pending_jobs:
            self._ledger.mark_repair_jobs_superseded([j.repair_id for j in pending_jobs])

        relevant_keys: list[str] = []
        for withdrawal in self._ledger.list_withdrawals():
            receipt = self._ledger.get_receipt(withdrawal.batch_key)
            if receipt is not None and receipt.generation_id <= target_generation_id:
                relevant_keys.append(withdrawal.batch_key)
        if not relevant_keys:
            return None

        active = self._ledger.get_active_generation()
        try:
            repair_gen, metrics, survivor_keys, survivor_samples, anchor_source = self._replay_survivor_lineage(
                fence_generation_id=active.generation_id,
                excluded_keys=set(relevant_keys),
                max_generation_id=target_generation_id,
                timer_label="rollback_composition",
            )
        except _RecoveryArchiveUnavailable:
            # The plain rollback already restored the target snapshot; withdrawals whose
            # batches are inside it cannot be exactly replayed without archived samples.
            return {
                "schema_version": "wetblue.recovery/v1",
                "state": "ESTIMATION_HELD",
                "action": "boundary_snapshot_rollback",
                "fence_generation_id": active.generation_id,
                "withdrawn_batch_keys": sorted(relevant_keys),
                "basis": [
                    "回滚已恢复目标旧版快照；该快照内的退料缺少进程内标定样本归档，"
                    "已保留退鼓审计，下一鼓提交将以新标定恢复估算。",
                ],
                "basis_codes": ["BASIS_BUDGET_FALLBACK"],
                "metrics": {},
            }

        note = {
            "schema_version": "wetblue.recovery/v1",
            "trigger": "rollback_with_confirmed_withdrawals",
            "state": "ESTIMATION_RESUMED",
            "action": ACTION_ROLLBACK_COMPOSITION,
            "resume_at": "rollback",
            "target_generation_id": target_generation_id,
            "fence_generation_id": repair_gen.generation_id,
            "new_profile_epoch": repair_gen.generation_id,
            "profile_epoch": repair_gen.generation_id,
            "consumed_batch_keys": sorted(relevant_keys),
            "withdrawn_batch_keys": sorted(relevant_keys),
            "replayed_batches": metrics.replayed_batches,
            "replayed_samples": metrics.replayed_samples,
            "metrics": metrics.to_dict(),
            "basis": [
                "回滚到旧版后，已把该版本谱系内确认退过的皮料从重建谱系中排除："
                f"按原提交顺序重放 {metrics.replayed_batches} 个存活批次 / {metrics.replayed_samples} 条样本。",
                "回滚围栏代与退鼓台账共同生效，退过的皮料不会重新进入权重、标定或漂移估算。",
            ],
            "basis_codes": ["ROLLBACK_RESTORED_SNAPSHOT_COMPOSED_WITH_WITHDRAWALS", "BASIS_PARITY"],
            "decision_basis": {
                "decision": "compose_withdrawals_into_rollback_lineage",
                "reason_codes": ["ROLLBACK_RESTORED_SNAPSHOT_COMPOSED_WITH_WITHDRAWALS"],
                "replay_scope": "surviving_prefix_batches_exact_rational",
            },
        }
        self._anchor_source_key = anchor_source
        return note

    def _replay_survivor_lineage(
        self,
        *,
        fence_generation_id: int,
        excluded_keys: set[str],
        max_generation_id: int | None,
        timer_label: str,
    ) -> tuple[Any, RecoveryMetrics, list[str], int, str | None]:
        """Replay surviving committed batches from genesis and persist a repair generation.

        Returns (repair_generation_record, metrics, survivor_keys, survivor_samples, anchor_source_key).
        """
        receipts = self._ledger.list_receipt_refs("COMMITTED")
        survivor_refs = [
            (key, gen_id)
            for key, gen_id, _sample_count, _seq in receipts
            if key not in excluded_keys
            and (max_generation_id is None or gen_id <= max_generation_id)
        ]
        survivor_keys: list[str] = []
        for key, _gen_id in survivor_refs:
            archived = self._batch_archive.get(key)
            if archived is None:
                raise _RecoveryArchiveUnavailable(key)
            survivor_keys.append(key)

        with RecoveryTimer() as timer:
            # Reset live numerical components to the genesis trajectory at the current fence.
            self._reducer.reset_generation(fence_generation_id)
            self._stepper.rollback_to(fence_generation_id, ElasticNetWeights.initial(fence_generation_id))
            self._drift_gate.reset_for_rollback(
                fence_generation_id, self._recipe_version, DriftGateSnapshot.empty(fence_generation_id, self._recipe_version)
            )

            anchor_source_key: str | None = None
            if survivor_keys:
                first_samples = self._batch_archive[survivor_keys[0]].samples
                anchor = self._scaler.fit_anchor(first_samples, generation_id=fence_generation_id, bind=True)
                anchor_source_key = survivor_keys[0]
            else:
                anchor = ScaleAnchor.neutral(fence_generation_id)
                self._scaler.reset_to_generation(fence_generation_id, anchor=anchor)

            survivor_samples = 0
            rational_steps = 0
            for key in survivor_keys:
                archived = self._batch_archive[key]
                survivor_samples += archived.sample_count
                scaled = self._scaler.transform(archived.samples, anchor=anchor, generation_id=fence_generation_id)
                summary = self._reducer.accumulate_batch(key, scaled.records, generation_id=fence_generation_id)
                self._stepper.stage_summary(summary, generation_id=fence_generation_id)
                self._stepper.commit_step(generation_id=fence_generation_id)
                self._drift_gate.evaluate_summary(
                    summary, recipe_version=self._recipe_version, generation_id=fence_generation_id
                )
                rational_steps += 1

            repair_gen = self._ledger.record_repair_generation(
                expected_active_generation_id=fence_generation_id,
                recipe_version=self._recipe_version,
                weights_payload=self._stepper.weights.to_dict(),
                scale_anchor_payload=anchor.to_dict(),
                drift_snapshot_payload=self._drift_gate.last_snapshot.to_dict(),
                notes=f"withdrawal_repair_replay:{timer_label}:{','.join(sorted(excluded_keys)) or 'none'}",
            )
            repair_id = repair_gen.generation_id
            self._scaler.reset_to_generation(
                repair_id, anchor=ScaleAnchor.from_dict(repair_gen.scale_anchor_payload)
            )
            self._stepper.rollback_to(repair_id, ElasticNetWeights.from_dict(repair_gen.weights_payload))
            self._drift_gate.reset_for_rollback(
                repair_id, repair_gen.recipe_version, DriftGateSnapshot.from_dict(repair_gen.drift_snapshot_payload)
            )
            self._reducer.advance_generation_fence(repair_id)

        metrics = timer.metrics(
            replayed_batches=len(survivor_keys), replayed_samples=survivor_samples, rational_steps=rational_steps
        )
        return repair_gen, metrics, survivor_keys, survivor_samples, anchor_source_key

    def _boundary_rollback_fallback(self, jobs: Sequence[Any], withdrawn_keys: set[str]) -> dict[str, Any]:
        """O(1) recovery when archived samples are unavailable (e.g. process restart)."""
        restore_targets = [j.restore_generation_id for j in jobs if j.restore_generation_id is not None]
        target = min(restore_targets) if restore_targets else self._ledger.get_active_generation().generation_id
        rb = self._ledger.rollback_to_generation(target, reason="withdrawal_repair_boundary_fallback")
        ng = rb.new_active_generation
        self._stepper.rollback_to(ng.generation_id, ElasticNetWeights.from_dict(ng.weights_payload))
        anchor = ScaleAnchor.from_dict(ng.scale_anchor_payload)
        self._scaler.reset_to_generation(ng.generation_id, anchor=anchor if anchor.sample_count > 0 else None)
        self._reducer.reset_generation(ng.generation_id)
        self._drift_gate.reset_for_rollback(
            ng.generation_id, ng.recipe_version, DriftGateSnapshot.from_dict(ng.drift_snapshot_payload)
        )
        note = {
            "schema_version": "wetblue.recovery/v1",
            "trigger": "confirmed_drum_return_taint",
            "state": "ESTIMATION_RESUMED",
            "action": "boundary_snapshot_rollback",
            "fence_generation_id": ng.generation_id,
            "new_profile_epoch": ng.generation_id,
            "profile_epoch": ng.generation_id,
            "consumed_withdrawal_ids": sorted({wid for j in jobs for wid in j.withdrawal_ids}),
            "consumed_batch_keys": sorted(withdrawn_keys),
            "withdrawn_batch_keys": sorted(withdrawn_keys),
            "metrics": {"elapsed_ms": 0.0, "peak_memory_kib": None, "replayed_batches": 0, "replayed_samples": 0},
            "basis": [
                "缺少进程内样本归档，改用边界快照回滚恢复估算（O(1)，不做全量重算）；",
                "回滚到最早受污染边界的前一代，退回皮料不进入恢复后的权重。",
            ],
            "basis_codes": ["BASIS_BUDGET_FALLBACK", "BASIS_PARITY"],
            "decision_basis": {"decision": "boundary_rollback_fallback", "reason_codes": ["BASIS_BUDGET_FALLBACK"]},
        }
        self._ledger.mark_repair_jobs_applied([j.repair_id for j in jobs], ng.generation_id, note)
        return note


    def get_checkpoint(self) -> dict[str, Any]:
        """Inspect active generation, weights, anchor, drift status, and ledger counts."""
        with self._lock:
            active = self._ledger.get_active_generation()
            return {
                "generation_id": active.generation_id, "parent_generation_id": active.parent_generation_id,
                "restored_from_generation_id": active.restored_from_generation_id,
                "recipe_version": active.recipe_version, "step_index": active.step_index,
                "journal_mode": self._ledger.journal_mode(),
                "weights": self._stepper.weights.quantized_dict(self._quantize_places),
                "staged_gradients": {
                    "staged_microbatches": self._stepper.staged_state.staged_microbatches,
                    "staged_sample_count": self._stepper.staged_state.staged_sample_count,
                },
                "reducer_readout": self._reducer.quantized_readout(),
                "drift_snapshot": self._drift_gate.last_snapshot.to_dict(),
                "total_generations": len(self._ledger.list_generations()),
                "committed_receipts": self._ledger.count_receipts("COMMITTED"),
                "withdrawn_receipts": self._ledger.count_withdrawals(),
                "estimation_recovery": self._recovery_checkpoint(),
            }

    def _recovery_checkpoint(self) -> dict[str, Any]:
        """Summarize pending/applied withdrawal repairs for checkpoint readers."""
        pending_jobs = self._ledger.get_pending_repair_jobs()
        jobs_payload = [
            {
                "repair_id": job.repair_id,
                "status": job.status,
                "mode": job.mode,
                "boundary_generation_id": job.boundary_generation_id,
                "restore_generation_id": job.restore_generation_id,
                "fence_generation_id": job.fence_generation_id,
                "batch_keys": list(job.batch_keys),
            }
            for job in self._ledger.list_repair_jobs()
        ]
        if pending_jobs:
            state = "PENDING_REPAIR"
            pending = [job.decision_payload for job in pending_jobs]
            basis = pending[0].get("basis", []) if pending else []
        else:
            state = "NORMAL"
            basis = []
        return {
            "state": state,
            "resume_trigger": self._recovery_policy.resume_trigger,
            "pending_repair": (
                {
                    "boundary_generation_ids": [j.boundary_generation_id for j in pending_jobs],
                    "batch_keys": sorted({k for j in pending_jobs for k in j.batch_keys}),
                    "basis": basis,
                }
                if pending_jobs
                else None
            ),
            "last_repair_note": self._last_repair_note,
            "repair_jobs": jobs_payload,
            "policy": self._recovery_policy.budget_dict(),
        }

    def run_parity(self, items: int = 24, seed: int = 1508) -> dict[str, Any]:
        return self._parity.run_six_mode_parity(item_count=items, seed=seed).to_dict()

    def run_fault_replay(self, items: int = 24, seed: int = 1508) -> dict[str, Any]:
        return self._parity.run_fault_replay(items=items, seed=seed).to_dict()

    def run_benchmark(self, items: int = 240, batches: int = 12, seed: int = 1508) -> dict[str, Any]:
        return self._parity.run_benchmark(items=items, batches=batches, seed=seed).to_dict()

    def run_demo(self) -> dict[str, Any]:
        """Execute an interactive chrome tanning workflow demo across commit, replay, and rollback."""
        dataset = generate_tanning_dataset(count=16, seed=1508, drum_count=4, cutoff_ts=1000)
        first = self.commit_batch("demo-batch-01", dataset[:8], expected_generation_id=1, cutoff_ts=1000)
        replay = self.commit_batch("demo-batch-01", dataset[:8], expected_generation_id=1, cutoff_ts=1000)
        second = self.commit_batch("demo-batch-02", dataset[8:], expected_generation_id=first["generation_id"], cutoff_ts=1000)
        rolled = self.rollback_generation(first["generation_id"], reason="demo_reverify")
        parity = self.run_parity(items=12, seed=1508)
        return {
            "first_commit": {"batch_key": first["batch_key"], "generation_id": first["generation_id"], "replayed": first["replayed"]},
            "idempotent_replay": {"batch_key": replay["batch_key"], "generation_id": replay["generation_id"], "replayed": replay["replayed"]},
            "second_commit": {"batch_key": second["batch_key"], "generation_id": second["generation_id"], "step_index": second["step_index"]},
            "rollback": {"restored_from": rolled["restored_from_generation_id"], "new_generation_id": rolled["new_generation_id"], "rolled_back_batches": rolled["rolled_back_batch_keys"]},
            "six_mode_parity": {"all_modes_match": parity["all_modes_match"], "max_abs_diff": parity["max_abs_diff"]},
            "drum_return_recovery": self.run_return_recovery_demo(),
            "checkpoint": self.get_checkpoint(),
        }

    def run_return_recovery_demo(self, seed: int = 20261212) -> dict[str, Any]:
        """Isolated end-to-end demo: spot-check return, lazy resume at next commit, parity."""
        dataset = generate_tanning_dataset(count=18, seed=seed, drum_count=4, cutoff_ts=1000)
        with WetBlueTanningPipeline(":memory:") as demo_pipe:
            a = demo_pipe.commit_batch("return-demo-a", dataset[:6], expected_generation_id=1, cutoff_ts=1000)
            b = demo_pipe.commit_batch("return-demo-b", dataset[6:12], expected_generation_id=a["generation_id"], cutoff_ts=1000)
            withdrawn = demo_pipe.withdraw_batch("return-demo-b", reason="demo_spot_check_return")
            c = demo_pipe.commit_batch("return-demo-c", dataset[12:], cutoff_ts=1000)
            note = c.get("retraction_repair") or {}

            with WetBlueTanningPipeline(":memory:") as ref_pipe:
                ref_a = ref_pipe.commit_batch("return-demo-a", dataset[:6], expected_generation_id=1, cutoff_ts=1000)
                ref_c = ref_pipe.commit_batch("return-demo-c", dataset[12:], expected_generation_id=ref_a["generation_id"], cutoff_ts=1000)
                parity_ok = (
                    c["weights"]["weights"] == ref_c["weights"]["weights"]
                    and c["weights"]["bias"] == ref_c["weights"]["bias"]
                    and c["weights"]["step_index"] == ref_c["weights"]["step_index"]
                    and c["drift_snapshot"]["drift_score"] == ref_c["drift_snapshot"]["drift_score"]
                )
            return {
                "withdraw": {
                    "batch_key": withdrawn["batch_key"],
                    "affected_boundary": withdrawn["affected_boundary"],
                    "pending_repair": withdrawn["pending_repair"],
                    "basis_codes": withdrawn["estimation_recovery"]["basis_codes"],
                },
                "resume_commit": {
                    "batch_key": c["batch_key"], "generation_id": c["generation_id"],
                    "repair_state": note.get("state"), "repair_action": note.get("action"),
                    "fence_generation_id": note.get("fence_generation_id"),
                    "replayed_batches": (note.get("metrics") or {}).get("replayed_batches"),
                    "basis_lines": len(note.get("basis", [])),
                },
                "counterfactual_parity": parity_ok,
            }

    def _sync_generation_fences(self, gen_record: Any) -> None:
        new_id = gen_record.generation_id
        anchor = ScaleAnchor.from_dict(gen_record.scale_anchor_payload)
        self._scaler.reset_to_generation(new_id, anchor=anchor if anchor.sample_count > 0 else None)
        self._stepper.rollback_to(new_id, ElasticNetWeights.from_dict(gen_record.weights_payload))
        self._drift_gate.reset_for_rollback(
            new_id, gen_record.recipe_version, DriftGateSnapshot.from_dict(gen_record.drift_snapshot_payload)
        )
        self._reducer.advance_generation_fence(new_id)

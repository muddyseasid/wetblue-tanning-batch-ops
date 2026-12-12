"""End-to-end orchestration pipeline connecting all seven tanning domain packages."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any, Sequence

from wetblue_tanning_batch.chrome_shrink_scale import ChromeShrinkScaler, ScaleAnchor
from wetblue_tanning_batch.drum_hide_ingest import DrumHideIngestor, IngestPolicy, RawDrumTelemetry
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
        "http": {"host": "127.0.0.1", "port": 8000},
    }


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
                return {
                    "batch_key": existing.batch_key, "replayed": True, "generation_id": gen.generation_id,
                    "step_index": gen.step_index, "sample_count": existing.sample_count,
                    "weights": ElasticNetWeights.from_dict(gen.weights_payload).quantized_dict(),
                    "drift_status": gen.drift_snapshot_payload.get("gate_status", "PASS"),
                }

            active_gen = self._ledger.get_active_generation()
            target_gen = active_gen.generation_id if expected_generation_id is None else expected_generation_id
            if target_gen != active_gen.generation_id:
                raise StaleGenerationError(f"Expected generation {target_gen}, active is {active_gen.generation_id}")
            eff_recipe = self._recipe_version if recipe_version is None else recipe_version
            if eff_recipe != self._drift_gate.recipe_version:
                raise RecipeVersionFenceError(f"Recipe version '{eff_recipe}' != '{self._drift_gate.recipe_version}'")

            ingest = self._ingestor.ingest_batch(raw_records, cutoff_ts=cutoff_ts)
            anchor = (
                self._scaler.fit_anchor(ingest.samples, generation_id=target_gen)
                if self._scaler.active_anchor is None or self._scaler.active_anchor.sample_count == 0
                else self._scaler.active_anchor
            )
            scaled = self._scaler.transform(ingest.samples, anchor=anchor, generation_id=target_gen)
            batch_sum = self._reducer.accumulate_batch(clean_key, scaled.records, generation_id=target_gen)
            self._stepper.stage_summary(batch_sum, generation_id=target_gen)
            step = self._stepper.commit_step(generation_id=target_gen)
            drift = self._drift_gate.evaluate_summary(batch_sum, recipe_version=eff_recipe, generation_id=target_gen)

            commit = self._ledger.commit_generation(
                clean_key, digest, target_gen, eff_recipe, batch_sum.total.count,
                batch_sum.to_dict(), step.weights_after.to_dict(), anchor.to_dict(), drift.to_dict(), notes,
            )
            self._sync_generation_fences(commit.generation)
            return {
                "batch_key": commit.receipt.batch_key, "replayed": commit.replayed,
                "generation_id": commit.generation.generation_id, "step_index": commit.generation.step_index,
                "sample_count": ingest.accepted_count,
                "ingest_stats": {
                    "raw_count": ingest.raw_count, "masked_slots": ingest.masked_slots,
                    "non_finite_rejected": ingest.non_finite_rejected,
                    "future_cutoff_filtered": ingest.future_cutoff_filtered,
                },
                "weights": self._stepper.weights.quantized_dict(self._quantize_places),
                "drift_snapshot": self._drift_gate.last_snapshot.to_dict(),
            }

    def withdraw_batch(self, batch_key: str, reason: str = "late_drum_withdrawal") -> dict[str, Any]:
        """Retract a late/contaminated drum batch from reducer and checkpoint ledger."""
        with self._lock:
            active_gen = self._ledger.get_active_generation()
            delta_payload: dict[str, Any] = {}
            if batch_key in self._reducer.active_batch_keys:
                delta_payload = self._reducer.retract_batch(batch_key, reason=reason).retracted_summary.to_dict()
            rec = self._ledger.record_withdrawal(batch_key, active_gen.generation_id, reason, delta_payload)
            return {
                "withdrawal_id": rec.withdrawal_id, "batch_key": rec.batch_key,
                "generation_id": rec.generation_id, "reason": rec.reason,
                "remaining_readout": self._reducer.quantized_readout(),
            }

    def rollback_generation(self, target_generation_id: int, reason: str = "operator_rollback") -> dict[str, Any]:
        """Atomically roll back ledger and fence/wipe downstream scaler, reducer, stepper, gate."""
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
            return {
                "target_generation_id": rb.target_generation_id, "previous_generation_id": rb.previous_generation_id,
                "new_generation_id": ng.generation_id, "restored_from_generation_id": ng.restored_from_generation_id,
                "wiped_staged_microbatches": wiped, "rolled_back_generations": list(rb.rolled_back_generations),
                "rolled_back_batch_keys": list(rb.rolled_back_batch_keys),
                "weights": self._stepper.weights.quantized_dict(self._quantize_places),
                "drift_snapshot": self._drift_gate.last_snapshot.to_dict(),
            }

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
                "committed_receipts": len(self._ledger.list_receipts(status="COMMITTED")),
                "withdrawn_receipts": len(self._ledger.list_withdrawals()),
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
            "checkpoint": self.get_checkpoint(),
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

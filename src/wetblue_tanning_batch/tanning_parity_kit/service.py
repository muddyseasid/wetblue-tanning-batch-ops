"""Six-mode parity suite, rollback/withdrawal fault replay, and tracemalloc benchmark."""

from __future__ import annotations

import hashlib
import json
import random
import time
import tracemalloc
from decimal import Decimal
from typing import Sequence

from wetblue_tanning_batch.chrome_shrink_scale import ChromeShrinkScaler, ScaleAnchor
from wetblue_tanning_batch.drum_hide_ingest import (
    FEATURE_NAMES,
    DrumHideIngestor,
    IngestPolicy,
    RawDrumTelemetry,
)
from wetblue_tanning_batch.hide_ckpt_ledger import (
    BatchIdempotencyConflictError,
    HideCheckpointLedger,
    StaleGenerationError,
)
from wetblue_tanning_batch.liquor_grad_step import (
    ElasticNetConfig,
    ElasticNetWeights,
    GenerationFenceError,
    LiquorGradientStepper,
)
from wetblue_tanning_batch.scald_drift_gate import DriftPolicy, ScaldDriftGate
from wetblue_tanning_batch.tannery_shard_sum import TanneryShardReducer
from wetblue_tanning_batch.tanning_parity_kit.contracts import (
    BenchMetrics,
    FaultReplayReport,
    ParityModeResult,
    SixModeParityReport,
)


def generate_tanning_dataset(
    count: int = 24,
    seed: int = 1508,
    drum_count: int = 4,
    channel_offset: float = 0.0,
    cutoff_ts: int = 1000,
) -> list[RawDrumTelemetry]:
    """Generate deterministic wet-blue chrome tanning telemetry records."""
    rng = random.Random(seed)
    offset_dec = Decimal(str(channel_offset)) if channel_offset != 0 else Decimal(0)
    records: list[RawDrumTelemetry] = []
    for idx in range(count):
        drum_idx = (idx % drum_count) + 1
        bundle_idx = (idx // drum_count) + 1
        ph = round(3.15 + rng.uniform(-0.35, 0.45), 4)
        cr = round(1.95 + rng.uniform(-0.30, 0.35), 4)
        fl = round(0.85 + rng.uniform(-0.15, 0.20), 4)
        rpm = round(11.5 + rng.uniform(-2.0, 2.5), 4)
        tc = round(34.0 + rng.uniform(-3.0, 3.5), 4)
        ts = round(
            99.8 + 1.6 * (cr - 1.95) + 0.9 * (ph - 3.15) - 0.4 * (fl - 0.85)
            + 0.12 * (tc - 34.0) + rng.uniform(-0.25, 0.25),
            4,
        )
        records.append(
            RawDrumTelemetry(
                f"DRUM-{drum_idx:02d}", f"LOT-{bundle_idx:03d}", idx, cutoff_ts - count + idx,
                str(Decimal(str(ph)) + offset_dec) if offset_dec else ph,
                str(Decimal(str(cr)) + offset_dec) if offset_dec else cr,
                fl, rpm, str(Decimal(str(tc)) + offset_dec) if offset_dec else tc, ts,
            )
        )
    return records


def inject_faulty_and_padded_frames(
    records: Sequence[RawDrumTelemetry],
    cutoff_ts: int = 1000,
) -> list[RawDrumTelemetry]:
    """Interleave padded slots, non-finite sentinels, and post-cutoff future telemetry."""
    enriched: list[RawDrumTelemetry] = []
    for idx, rec in enumerate(records):
        enriched.append(rec)
        if idx % 3 == 0:
            enriched.append(
                RawDrumTelemetry("", "", 9000 + idx, cutoff_ts - 10, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True, 0)
            )
        if idx % 5 == 0:
            enriched.append(
                RawDrumTelemetry(rec.tannery_drum, "BAD-SENTINEL", 9500 + idx, cutoff_ts - 5, float("nan"), -9999.0, 1.0, 10.0, 35.0, 101.0)
            )
        if idx % 6 == 0:
            enriched.append(
                RawDrumTelemetry(rec.tannery_drum, "FUTURE-STAGE", 9800 + idx, cutoff_ts + 120, 3.9, 2.2, 0.9, 12.0, 41.0, 107.0)
            )
    return enriched


class TanningParityHarness:
    """Executes six-mode numerical parity, fault replay, and linear-memory benchmarks."""

    def __init__(
        self,
        recipe_version: str = "cr-wb-2026.1",
        shard_count: int = 4,
        elastic_config: ElasticNetConfig | None = None,
        drift_policy: DriftPolicy | None = None,
    ) -> None:
        self._recipe_version = recipe_version
        self._shard_count = shard_count
        self._elastic_config = elastic_config or ElasticNetConfig()
        self._drift_policy = drift_policy or DriftPolicy()

    def _execute_mode(
        self, mode: str, raw_chunks: Sequence[Sequence[RawDrumTelemetry]], anchor: ScaleAnchor, cutoff_ts: int
    ) -> ParityModeResult:
        ingestor = DrumHideIngestor(IngestPolicy(shard_count=self._shard_count, cutoff_ts=cutoff_ts))
        scaler = ChromeShrinkScaler(generation_id=1)
        scaler.reset_to_generation(1, anchor=anchor)
        reducer = TanneryShardReducer(generation_id=1)
        stepper = LiquorGradientStepper(self._elastic_config, ElasticNetWeights.initial(1))
        drift_gate = ScaldDriftGate(self._recipe_version, 1, self._drift_policy)

        partials, accepted = [], 0
        for chunk in raw_chunks:
            ing = ingestor.ingest_batch(chunk, cutoff_ts=cutoff_ts)
            accepted += ing.accepted_count
            scaled = scaler.transform(ing.samples, anchor=anchor, generation_id=1)
            summary = reducer.reduce_records(scaled.records, generation_id=1)
            partials.append(summary)
            stepper.stage_summary(summary, generation_id=1)

        merged = reducer.merge_summaries(partials, generation_id=1)
        readout = reducer.quantized_readout(merged)
        step = stepper.commit_step(generation_id=1)
        drift = drift_gate.evaluate_summary(merged, recipe_version=self._recipe_version, generation_id=1)
        wq = step.weights_after.quantized_dict()
        return ParityModeResult(
            mode=mode, accepted_count=accepted, microbatches_merged=step.microbatches_merged,
            shrink_temp_mean=readout["shrink_temp_mean"],
            channel_means={n: readout["channels"][n]["mean"] for n in FEATURE_NAMES},
            weights=wq["weights"], bias=wq["bias"], drift_score=str(drift.drift_score),
            drum_weights={e.tannery_drum: str(e.normalized_weight) for e in drift.active_drums},
        )

    def run_six_mode_parity(
        self, item_count: int = 24, seed: int = 1508, micro_batch_size: int = 3, channel_offset: float = 0.0
    ) -> SixModeParityReport:
        """Verify exact parity across single, micro, full, shuffled, sharded, and padded modes."""
        cutoff_ts = 1000
        base = generate_tanning_dataset(item_count, seed, 4, channel_offset, cutoff_ts)
        ingestor = DrumHideIngestor(IngestPolicy(shard_count=self._shard_count, cutoff_ts=cutoff_ts))
        clean = ingestor.ingest_batch(base, cutoff_ts=cutoff_ts).samples
        anchor = ChromeShrinkScaler(generation_id=1).fit_anchor(clean, generation_id=1)

        shuffled = list(base)
        random.Random(seed + 99).shuffle(shuffled)
        key_map = {(r.tannery_drum, r.hide_bundle, r.sample_seq): r for r in base}
        shard_chunks = [
            [key_map[s.canonical_key] for s in bucket]
            for _, bucket in sorted(ingestor.partition_by_shard(clean).items()) if bucket
        ]
        mode_inputs = [
            ("full", [base]), ("single", [[r] for r in base]),
            ("micro", [base[i : i + micro_batch_size] for i in range(0, len(base), micro_batch_size)]),
            ("shuffled", [shuffled]), ("sharded", shard_chunks),
            ("padded", [inject_faulty_and_padded_frames(base, cutoff_ts=cutoff_ts)]),
        ]
        results = tuple(self._execute_mode(m, chunks, anchor, cutoff_ts) for m, chunks in mode_inputs)
        ref, max_diff, all_match = results[0], Decimal("0.0000000000"), True
        for item in results[1:]:
            diffs = [
                abs(Decimal(item.shrink_temp_mean) - Decimal(ref.shrink_temp_mean)),
                abs(Decimal(item.bias) - Decimal(ref.bias)),
                abs(Decimal(item.drift_score) - Decimal(ref.drift_score)),
                *(abs(Decimal(item.channel_means[n]) - Decimal(ref.channel_means[n])) for n in FEATURE_NAMES),
                *(abs(Decimal(item.weights[n]) - Decimal(ref.weights[n])) for n in FEATURE_NAMES),
            ]
            if item.drum_weights.keys() != ref.drum_weights.keys():
                all_match = False
            else:
                diffs.extend(abs(Decimal(item.drum_weights[d]) - Decimal(ref.drum_weights[d])) for d in ref.drum_weights)
            local_max = max(diffs)
            max_diff = max(max_diff, local_max)
            if local_max != 0 or item.accepted_count != ref.accepted_count:
                all_match = False
        return SixModeParityReport(seed, item_count, all_match, f"{max_diff:.10f}", ref.mode, results)

    def run_fault_replay(self, items: int = 24, seed: int = 1508) -> FaultReplayReport:
        """Run end-to-end fault replay: parity, shift invariance, idempotency, withdrawal, rollback."""
        parity = self.run_six_mode_parity(item_count=items, seed=seed)
        shifted = self.run_six_mode_parity(item_count=items, seed=seed, channel_offset=1e9)
        offset_ok = (
            shifted.all_modes_match and parity.modes[0].weights == shifted.modes[0].weights
            and parity.modes[0].bias == shifted.modes[0].bias
        )

        records = generate_tanning_dataset(count=12, seed=seed + 7, cutoff_ts=1000)
        batch_a, batch_b = records[:6], records[6:]
        ingestor = DrumHideIngestor(IngestPolicy(shard_count=4, cutoff_ts=1000))
        scaler, reducer = ChromeShrinkScaler(generation_id=1), TanneryShardReducer(generation_id=1)
        stepper = LiquorGradientStepper(self._elastic_config, ElasticNetWeights.initial(1))
        gate = ScaldDriftGate(self._recipe_version, 1)

        with HideCheckpointLedger(":memory:") as ledger:
            anchor = scaler.fit_anchor(ingestor.ingest_batch(batch_a).samples, generation_id=1)
            ledger.bootstrap_if_empty(self._recipe_version, stepper.weights.to_dict(), anchor.to_dict(), gate.last_snapshot.to_dict())
            sc_a = scaler.transform(ingestor.ingest_batch(batch_a).samples, anchor=anchor)
            sum_a = reducer.accumulate_batch("batch-A", sc_a.records, generation_id=1)
            stepper.stage_summary(sum_a, generation_id=1)
            step_a = stepper.commit_step(generation_id=1, advance_generation_id=2)
            drift_a = gate.evaluate_summary(sum_a, generation_id=1, advance_generation_id=2)
            dig_a = ingestor.compute_payload_digest(batch_a)
            c1 = ledger.commit_generation("batch-A", dig_a, 1, self._recipe_version, sum_a.total.count, sum_a.to_dict(), step_a.weights_after.to_dict(), anchor.to_dict(), drift_a.to_dict())
            c2 = ledger.commit_generation("batch-A", dig_a, 1, self._recipe_version, sum_a.total.count, sum_a.to_dict(), step_a.weights_after.to_dict(), anchor.to_dict(), drift_a.to_dict())
            idem_ok, conflict_ok = (not c1.replayed) and c2.replayed, False
            try:
                ledger.commit_generation("batch-A", ingestor.compute_payload_digest(batch_b), 2, self._recipe_version, 6, sum_a.to_dict(), step_a.weights_after.to_dict(), anchor.to_dict(), drift_a.to_dict())
            except BatchIdempotencyConflictError:
                conflict_ok = True

            scaler.reset_to_generation(2, anchor=anchor)
            reducer.reset_generation(2)
            s_a2 = reducer.accumulate_batch("batch-A-copy", sc_a.records, generation_id=2)
            sc_b = scaler.transform(ingestor.ingest_batch(batch_b).samples, anchor=anchor, generation_id=2)
            sum_b = reducer.accumulate_batch("batch-B", sc_b.records, generation_id=2)
            before_wd = reducer.quantized_readout(s_a2)
            reducer.retract_batch("batch-B", reason="contaminated_liquor")
            wd_exact = reducer.quantized_readout() == before_wd

            stepper.stage_summary(sum_b, generation_id=2)
            rb = ledger.rollback_to_generation(1, reason="fault_replay_rollback")
            ng = rb.new_active_generation.generation_id
            wiped = stepper.rollback_to(ng, ElasticNetWeights.from_dict(rb.new_active_generation.weights_payload))
            scaler.reset_to_generation(ng, anchor=anchor)
            reducer.reset_generation(ng)
            gate.reset_for_rollback(ng, self._recipe_version)

            fenced = False
            try:
                stepper.stage_summary(sum_b, generation_id=2)
            except GenerationFenceError:
                fenced = True
            try:
                ledger.commit_generation("batch-stale", ingestor.compute_payload_digest(batch_b), 2, self._recipe_version, 6, sum_b.to_dict(), step_a.weights_after.to_dict(), anchor.to_dict(), drift_a.to_dict())
                fenced = False
            except StaleGenerationError:
                pass

        wiped_ok = wiped == 1 and stepper.staged_state.staged_sample_count == 0
        all_ok = all([parity.all_modes_match, offset_ok, idem_ok, conflict_ok, wd_exact, fenced, wiped_ok])
        return FaultReplayReport(
            parity.all_modes_match, offset_ok, idem_ok, conflict_ok, wd_exact, fenced, wiped_ok, wiped, all_ok,
            {"parity_max_abs_diff": parity.max_abs_diff, "offset_parity_max_abs_diff": shifted.max_abs_diff, "rolled_back_to": 1},
        )

    def run_benchmark(self, items: int = 240, batches: int = 12, seed: int = 1508) -> BenchMetrics:
        """Benchmark streaming micro-batch throughput, P95 latency, and tracemalloc peak."""
        n_items = max(1, items)
        n_batches = max(1, min(batches, n_items))
        chunk_sz = max(1, (n_items + n_batches - 1) // n_batches)
        cutoff = n_items + 100
        dataset = generate_tanning_dataset(n_items, seed, 4, 0.0, cutoff)
        ingestor = DrumHideIngestor(IngestPolicy(shard_count=4, cutoff_ts=cutoff))
        scaler = ChromeShrinkScaler(generation_id=1)
        anchor = scaler.fit_anchor(ingestor.ingest_batch(dataset[: min(24, len(dataset))]).samples, generation_id=1)
        reducer = TanneryShardReducer(generation_id=1)
        stepper = LiquorGradientStepper(self._elastic_config, ElasticNetWeights.initial(1))
        gate = ScaldDriftGate(self._recipe_version, 1)

        latencies: list[float] = []
        last_summary = None
        tracemalloc.start()
        t0 = time.perf_counter()
        try:
            for idx in range(0, len(dataset), chunk_sz):
                bt0 = time.perf_counter()
                ing = ingestor.ingest_batch(dataset[idx : idx + chunk_sz], cutoff_ts=cutoff)
                sc = scaler.transform(ing.samples, anchor=anchor, generation_id=1)
                sm = reducer.reduce_records(sc.records, generation_id=1)
                last_summary = sm
                stepper.stage_summary(sm, generation_id=1)
                stepper.commit_step(generation_id=1)
                gate.evaluate_summary(sm, generation_id=1)
                latencies.append((time.perf_counter() - bt0) * 1000.0)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        final_digest = ""
        if last_summary is not None:
            final_digest = hashlib.sha256(
                json.dumps(last_summary.to_dict(), sort_keys=True, default=str).encode("utf-8")
            ).hexdigest()
        sorted_lat = sorted(latencies)
        p95 = sorted_lat[min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))]
        peak_kib = peak_bytes / 1024.0
        tput = (n_items / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0
        return BenchMetrics(n_items, len(latencies), round(elapsed_ms, 3), round(tput, 2), round(p95, 3), round(peak_kib, 2), round((peak_kib / n_items) * 1000.0, 2), final_digest)

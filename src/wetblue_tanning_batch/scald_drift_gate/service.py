"""Grain-scald drift monitoring, overflow-safe drum weighting, and outlier quarantine."""

from __future__ import annotations

from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from fractions import Fraction
from typing import Mapping

from wetblue_tanning_batch.drum_hide_ingest.contracts import FEATURE_NAMES
from wetblue_tanning_batch.scald_drift_gate.contracts import (
    DriftGateSnapshot,
    DriftPolicy,
    DrumWeightEntry,
    QuarantineRecord,
    RecipeVersionFenceError,
)
from wetblue_tanning_batch.tannery_shard_sum.contracts import RationalMoment, ShardExactSummary


def _to_decimal(val: Decimal | Fraction | float | int) -> Decimal:
    if isinstance(val, Decimal):
        return val
    if isinstance(val, Fraction):
        with localcontext() as ctx:
            ctx.prec = 40
            return Decimal(val.numerator) / Decimal(val.denominator)
    return Decimal(str(val))


def normalize_stability_scores(
    scores_by_drum: Mapping[str, Decimal | Fraction | float | int],
    temperature_scale: Decimal = Decimal("1.0"),
    places: int = 10,
) -> dict[str, Decimal]:
    """Compute overflow/underflow-safe max-shifted normalized weights in canonical order."""
    if not scores_by_drum:
        return {}
    if temperature_scale <= 0:
        raise ValueError("temperature_scale must be strictly positive")

    ordered_keys = sorted(scores_by_drum.keys())
    quantum, min_exp = Decimal(10) ** (-places), Decimal("-80")
    with localcontext() as ctx:
        ctx.prec, ctx.rounding = 44, ROUND_HALF_EVEN
        dec_scores = {k: _to_decimal(scores_by_drum[k]) for k in ordered_keys}
        max_score = max(dec_scores.values())
        exp_terms = {
            k: Decimal(0) if (dec_scores[k] - max_score) / temperature_scale < min_exp
            else ((dec_scores[k] - max_score) / temperature_scale).exp()
            for k in ordered_keys
        }
        total = sum(exp_terms.values(), Decimal(0))
        if total <= 0:
            uniform = (Decimal(1) / Decimal(len(ordered_keys))).quantize(quantum, rounding=ROUND_HALF_EVEN)
            weights = {k: uniform for k in ordered_keys}
        else:
            weights = {k: (exp_terms[k] / total).quantize(quantum, rounding=ROUND_HALF_EVEN) for k in ordered_keys}

        residual = Decimal(1) - sum(weights.values(), Decimal(0))
        if residual != 0:
            anchor = max(ordered_keys, key=lambda k: (dec_scores[k], k))
            weights[anchor] = (weights[anchor] + residual).quantize(quantum, rounding=ROUND_HALF_EVEN)
        return weights


class ScaldDriftGate:
    """Monitors cross-batch grain-scald drift with recipe fencing and drum quarantine."""

    def __init__(
        self, recipe_version: str = "cr-wb-2026.1", generation_id: int = 1, policy: DriftPolicy | None = None
    ) -> None:
        self._recipe_version = recipe_version
        self._generation_id = generation_id
        self._policy = policy or DriftPolicy()
        self._last_snapshot = DriftGateSnapshot.empty(generation_id, recipe_version)
        self._quarantine_history: dict[str, QuarantineRecord] = {}

    @property
    def recipe_version(self) -> str:
        return self._recipe_version

    @property
    def generation_id(self) -> int:
        return self._generation_id

    @property
    def last_snapshot(self) -> DriftGateSnapshot:
        return self._last_snapshot

    @property
    def quarantined_drums(self) -> tuple[QuarantineRecord, ...]:
        return tuple(self._quarantine_history[k] for k in sorted(self._quarantine_history.keys()))

    def reset_for_rollback(
        self, generation_id: int, recipe_version: str, snapshot: DriftGateSnapshot | None = None
    ) -> None:
        """Atomically re-fence drift gate and wipe post-rollback quarantine entries."""
        self._generation_id, self._recipe_version = generation_id, recipe_version
        self._quarantine_history.clear()
        if snapshot is None:
            self._last_snapshot = DriftGateSnapshot.empty(generation_id, recipe_version)
        else:
            rebound = DriftGateSnapshot(
                generation_id, recipe_version, snapshot.gate_status,
                snapshot.drift_score, snapshot.active_drums, snapshot.quarantined_drums,
            )
            self._last_snapshot = rebound
            for rec in rebound.quarantined_drums:
                self._quarantine_history[rec.tannery_drum] = rec

    def evaluate_summary(
        self,
        summary: ShardExactSummary,
        recipe_version: str | None = None,
        generation_id: int | None = None,
        advance_generation_id: int | None = None,
    ) -> DriftGateSnapshot:
        """Evaluate drum excursions, quarantine outliers, and normalize healthy drum weights."""
        target_recipe = self._recipe_version if recipe_version is None else recipe_version
        target_gen = summary.generation_id if generation_id is None else generation_id
        if target_recipe != self._recipe_version:
            raise RecipeVersionFenceError(f"Recipe mismatch: '{target_recipe}' != '{self._recipe_version}'")
        if target_gen != self._generation_id:
            raise RecipeVersionFenceError(f"Stale drift generation {target_gen}; active is {self._generation_id}")

        places = self._policy.readout_places
        quantum = Decimal(10) ** (-places)
        next_gen = self._generation_id if advance_generation_id is None else advance_generation_id
        if summary.total.count == 0 or not summary.per_drum:
            self._generation_id = next_gen
            self._last_snapshot = DriftGateSnapshot.empty(next_gen, self._recipe_version)
            return self._last_snapshot

        healthy_logits: dict[str, Decimal] = {}
        healthy_counts: dict[str, int] = {}
        healthy_excursions: dict[str, Decimal] = {}
        quarantined_now: list[QuarantineRecord] = []

        for drum_id in sorted(summary.per_drum.keys()):
            moment = summary.per_drum[drum_id]
            if moment.count == 0:
                continue
            exc = self._drum_excursion_score(moment)
            q_exc = exc.quantize(quantum, rounding=ROUND_HALF_EVEN)
            if exc > self._policy.quarantine_z_threshold:
                rec = QuarantineRecord(drum_id, next_gen, q_exc, "grain_scald_excursion_exceeded")
                quarantined_now.append(rec)
                self._quarantine_history[drum_id] = rec
            else:
                healthy_logits[drum_id] = (-exc).quantize(quantum, rounding=ROUND_HALF_EVEN)
                healthy_counts[drum_id], healthy_excursions[drum_id] = moment.count, exc

        norm_weights = normalize_stability_scores(healthy_logits, self._policy.temperature_scale, places)
        active_entries = tuple(
            DrumWeightEntry(d, healthy_counts[d], healthy_logits[d], norm_weights[d])
            for d in sorted(healthy_logits.keys())
        )
        with localcontext() as ctx:
            ctx.prec = 40
            weighted = (
                sum(healthy_excursions[e.tannery_drum] * e.normalized_weight for e in active_entries)
                if active_entries else max((q.excursion_score for q in quarantined_now), default=Decimal(0))
            )
            drift_score = weighted.quantize(quantum, rounding=ROUND_HALF_EVEN)

        if (not active_entries and quarantined_now) or drift_score >= self._policy.halt_drift_threshold:
            status = "HALT"
        elif drift_score >= self._policy.warn_drift_threshold or quarantined_now:
            status = "WARN"
        else:
            status = "PASS"

        self._generation_id = next_gen
        self._last_snapshot = DriftGateSnapshot(
            next_gen, self._recipe_version, status, drift_score, active_entries,
            tuple(sorted(quarantined_now, key=lambda q: q.tannery_drum)),
        )
        return self._last_snapshot

    def _drum_excursion_score(self, moment: RationalMoment) -> Decimal:
        with localcontext() as ctx:
            ctx.prec = 40
            n = Fraction(moment.count)
            max_chan = max(abs(_to_decimal(moment.sum_x[i] / n)) for i in range(len(FEATURE_NAMES)))
            temp_z = abs(_to_decimal(moment.sum_y / n) - self._policy.baseline_shrink_temp_c) / self._policy.baseline_temp_spread_c
            return max(max_chan, temp_z)

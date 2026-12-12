"""Ingestion, masking, causal cutoff, sentinel filtering, and canonical sharding."""

from __future__ import annotations

import hashlib
import json
import math
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any, Iterable, Sequence

from wetblue_tanning_batch.drum_hide_ingest.contracts import (
    FEATURE_NAMES,
    DrumHideSample,
    IngestBatchReport,
    IngestPolicy,
    IngestValidationError,
    RawDrumTelemetry,
)

_NON_FINITE_TOKENS = frozenset({"nan", "+nan", "-nan", "inf", "+inf", "-inf", "infinity", "-infinity"})


def compute_canonical_shard(
    tannery_drum: str, hide_bundle: str, sample_seq: int, shard_count: int
) -> int:
    """Assign a deterministic shard index from canonical drum/bundle/sequence tuple."""
    if shard_count <= 0:
        raise IngestValidationError("shard_count must be positive")
    token = f"{tannery_drum.strip()}|{hide_bundle.strip()}|{sample_seq}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(token).digest()[:8], "big") % shard_count


def parse_exact_rational(
    raw_value: Any,
    sentinel_abs_limit: float = 1e18,
    sentinel_codes: Sequence[float] = (-9999.0, -99999.0, 999999.0),
) -> Fraction | None:
    """Convert a finite non-sentinel numeric reading to an exact Fraction."""
    if raw_value is None or isinstance(raw_value, bool):
        return None
    if isinstance(raw_value, str):
        cleaned = raw_value.strip()
        if not cleaned or cleaned.lower() in _NON_FINITE_TOKENS:
            return None
        try:
            raw_value = Decimal(cleaned)
        except InvalidOperation:
            return None

    if isinstance(raw_value, Fraction):
        as_float = float(raw_value)
        if not math.isfinite(as_float) or abs(as_float) >= sentinel_abs_limit:
            return None
        return None if any(raw_value == Fraction(str(c)) for c in sentinel_codes) else raw_value

    if isinstance(raw_value, Decimal):
        if not raw_value.is_finite() or abs(float(raw_value)) >= sentinel_abs_limit:
            return None
        return None if any(raw_value == Decimal(str(c)) for c in sentinel_codes) else Fraction(raw_value)

    if isinstance(raw_value, (int, float)):
        as_float = float(raw_value)
        if not math.isfinite(as_float) or abs(as_float) >= sentinel_abs_limit:
            return None
        if any(as_float == c for c in sentinel_codes):
            return None
        text = repr(raw_value) if isinstance(raw_value, float) else str(raw_value)
        try:
            return Fraction(Decimal(text))
        except (InvalidOperation, ValueError):
            return None
    return None


class DrumHideIngestor:
    """Validates, masks, filters, deduplicates, and canonically shards drum telemetry."""

    def __init__(self, policy: IngestPolicy | None = None) -> None:
        self._policy = policy or IngestPolicy()
        if self._policy.shard_count <= 0:
            raise IngestValidationError("IngestPolicy.shard_count must be positive")

    @property
    def policy(self) -> IngestPolicy:
        return self._policy

    def ingest_batch(
        self,
        records: Iterable[RawDrumTelemetry | dict[str, Any]],
        cutoff_ts: int | None = None,
    ) -> IngestBatchReport:
        """Process raw telemetry into canonically sorted, valid DrumHideSample tuples."""
        eff_cutoff = self._policy.cutoff_ts if cutoff_ts is None else cutoff_ts
        raw_count = masked = non_finite = future_filtered = dupes = 0
        by_key: dict[tuple[str, str, int], DrumHideSample] = {}

        for item in records:
            raw_count += 1
            rec = self._coerce_record(item)
            if rec.is_padded or rec.mask_flag == 0 or not rec.tannery_drum.strip() or not rec.hide_bundle.strip():
                masked += 1
                continue
            if rec.sample_seq < 0:
                raise IngestValidationError(f"Negative sample_seq {rec.sample_seq} for drum {rec.tannery_drum}")
            if eff_cutoff is not None and rec.stage_ts > eff_cutoff:
                future_filtered += 1
                continue

            sample = self._parse_valid_sample(rec)
            if sample is None:
                non_finite += 1
                continue

            existing = by_key.get(sample.canonical_key)
            if existing is not None:
                if existing != sample:
                    raise IngestValidationError(f"Conflicting duplicate telemetry for key {sample.canonical_key}")
                dupes += 1
                continue
            by_key[sample.canonical_key] = sample

        ordered = tuple(by_key[k] for k in sorted(by_key.keys()))
        histogram = {idx: 0 for idx in range(self._policy.shard_count)}
        for sample in ordered:
            histogram[sample.shard_id] = histogram.get(sample.shard_id, 0) + 1
        return IngestBatchReport(ordered, raw_count, len(ordered), masked, non_finite, future_filtered, dupes, histogram)

    def partition_by_shard(self, samples: Sequence[DrumHideSample]) -> dict[int, tuple[DrumHideSample, ...]]:
        """Group validated samples by deterministic shard_id in canonical order."""
        buckets: dict[int, list[DrumHideSample]] = {idx: [] for idx in range(self._policy.shard_count)}
        for sample in sorted(samples, key=lambda s: s.canonical_key):
            buckets.setdefault(sample.shard_id, []).append(sample)
        return {sid: tuple(items) for sid, items in sorted(buckets.items())}

    def compute_payload_digest(self, records: Sequence[RawDrumTelemetry | dict[str, Any]]) -> str:
        """Compute deterministic SHA-256 digest of raw payload for idempotency checks."""
        rows: list[dict[str, Any]] = []
        for item in records:
            rec = self._coerce_record(item)
            rows.append({
                "tannery_drum": rec.tannery_drum.strip(), "hide_bundle": rec.hide_bundle.strip(),
                "sample_seq": rec.sample_seq, "stage_ts": rec.stage_ts,
                "bath_ph": str(rec.bath_ph), "cr2o3_offer_pct": str(rec.cr2o3_offer_pct),
                "float_ratio": str(rec.float_ratio), "drum_rpm": str(rec.drum_rpm),
                "liquor_temp_c": str(rec.liquor_temp_c), "shrink_temp_c": str(rec.shrink_temp_c),
                "is_padded": rec.is_padded, "mask_flag": rec.mask_flag,
            })
        rows.sort(key=lambda r: (r["tannery_drum"], r["hide_bundle"], r["sample_seq"], r["stage_ts"], r["is_padded"], r["mask_flag"]))
        return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    def _coerce_record(self, item: RawDrumTelemetry | dict[str, Any]) -> RawDrumTelemetry:
        if isinstance(item, RawDrumTelemetry):
            return item
        if isinstance(item, dict):
            try:
                return RawDrumTelemetry.from_mapping(item)
            except (TypeError, ValueError) as exc:
                raise IngestValidationError(f"Malformed telemetry record: {exc}") from exc
        raise IngestValidationError(f"Unsupported telemetry record type: {type(item).__name__}")

    def _parse_valid_sample(self, rec: RawDrumTelemetry) -> DrumHideSample | None:
        raw_vals = (rec.bath_ph, rec.cr2o3_offer_pct, rec.float_ratio, rec.drum_rpm, rec.liquor_temp_c)
        features: list[Fraction] = []
        for val in raw_vals:
            parsed = parse_exact_rational(val, self._policy.sentinel_abs_limit, self._policy.sentinel_codes)
            if parsed is None:
                return None
            features.append(parsed)
        target = parse_exact_rational(rec.shrink_temp_c, self._policy.sentinel_abs_limit, self._policy.sentinel_codes)
        if target is None or len(features) != len(FEATURE_NAMES):
            return None
        drum, bundle = rec.tannery_drum.strip(), rec.hide_bundle.strip()
        shard_id = compute_canonical_shard(drum, bundle, rec.sample_seq, self._policy.shard_count)
        return DrumHideSample(drum, bundle, rec.sample_seq, rec.stage_ts, shard_id, tuple(features), target)

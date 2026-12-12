"""Contracts for chrome tanning drum telemetry ingestion."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

FEATURE_NAMES: tuple[str, ...] = (
    "bath_ph",
    "cr2o3_offer_pct",
    "float_ratio",
    "drum_rpm",
    "liquor_temp_c",
)


class IngestValidationError(ValueError):
    """Raised when telemetry payloads violate structural or key-consistency rules."""


@dataclass(frozen=True)
class RawDrumTelemetry:
    """Raw chrome tanning bath telemetry reading from a rotating drum PLC or lab."""

    tannery_drum: str
    hide_bundle: str
    sample_seq: int
    stage_ts: int
    bath_ph: Any
    cr2o3_offer_pct: Any
    float_ratio: Any
    drum_rpm: Any
    liquor_temp_c: Any
    shrink_temp_c: Any
    is_padded: bool = False
    mask_flag: int = 1

    @classmethod
    def from_mapping(cls, payload: dict[str, Any]) -> RawDrumTelemetry:
        """Build a raw telemetry record from a JSON-compatible dictionary."""
        return cls(
            tannery_drum=str(payload.get("tannery_drum", "")),
            hide_bundle=str(payload.get("hide_bundle", "")),
            sample_seq=int(payload.get("sample_seq", -1)),
            stage_ts=int(payload.get("stage_ts", 0)),
            bath_ph=payload.get("bath_ph"),
            cr2o3_offer_pct=payload.get("cr2o3_offer_pct"),
            float_ratio=payload.get("float_ratio"),
            drum_rpm=payload.get("drum_rpm"),
            liquor_temp_c=payload.get("liquor_temp_c"),
            shrink_temp_c=payload.get("shrink_temp_c"),
            is_padded=bool(payload.get("is_padded", False)),
            mask_flag=int(payload.get("mask_flag", 1)),
        )


@dataclass(frozen=True)
class DrumHideSample:
    """Validated, causally filtered, and canonically sharded tanning sample."""

    tannery_drum: str
    hide_bundle: str
    sample_seq: int
    stage_ts: int
    shard_id: int
    features: tuple[Fraction, ...]
    shrink_temp_c: Fraction

    @property
    def canonical_key(self) -> tuple[str, str, int]:
        """Stable key ordering samples identically across execution modes."""
        return (self.tannery_drum, self.hide_bundle, self.sample_seq)


@dataclass(frozen=True)
class IngestPolicy:
    """Controls sharding, causal stage cutoffs, and sentinel filtering."""

    shard_count: int = 4
    cutoff_ts: int | None = None
    sentinel_abs_limit: float = 1e18
    sentinel_codes: tuple[float, ...] = (-9999.0, -99999.0, 999999.0)


@dataclass(frozen=True)
class IngestBatchReport:
    """Detailed outcome of ingesting a raw chrome tanning batch."""

    samples: tuple[DrumHideSample, ...]
    raw_count: int
    accepted_count: int
    masked_slots: int
    non_finite_rejected: int
    future_cutoff_filtered: int
    duplicate_dropped: int
    shard_histogram: dict[int, int] = field(default_factory=dict)

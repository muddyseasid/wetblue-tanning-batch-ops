"""Contracts for median-centered offset-invariant tanning feature scaling."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from wetblue_tanning_batch.drum_hide_ingest.contracts import FEATURE_NAMES


class ScalingFenceError(RuntimeError):
    """Raised when scaling is invoked with a stale generation fence."""


@dataclass(frozen=True)
class ScalingPolicy:
    """Configuration for median-centered spread estimation and zero guards."""

    mad_scale_factor: Fraction = Fraction(14826, 10000)
    min_spread: Fraction = Fraction(1, 10**12)
    sqrt_precision_digits: int = 18


@dataclass(frozen=True)
class ScaleAnchor:
    """Exact rational channel medians and spreads anchored to a training generation."""

    generation_id: int
    sample_count: int
    medians: tuple[Fraction, ...]
    spreads: tuple[Fraction, ...]
    zero_spread_features: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize exact rational anchor for SQLite generation checkpoints."""
        return {
            "generation_id": self.generation_id,
            "sample_count": self.sample_count,
            "medians": [f"{m.numerator}/{m.denominator}" for m in self.medians],
            "spreads": [f"{s.numerator}/{s.denominator}" for s in self.spreads],
            "zero_spread_features": list(self.zero_spread_features),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ScaleAnchor:
        """Reconstruct an exact rational ScaleAnchor from persisted checkpoint JSON."""
        return cls(
            generation_id=int(payload["generation_id"]),
            sample_count=int(payload["sample_count"]),
            medians=tuple(Fraction(item) for item in payload["medians"]),
            spreads=tuple(Fraction(item) for item in payload["spreads"]),
            zero_spread_features=tuple(str(name) for name in payload["zero_spread_features"]),
        )

    @classmethod
    def neutral(cls, generation_id: int) -> ScaleAnchor:
        """Create a safe identity anchor for empty or bootstrap generations."""
        dim = len(FEATURE_NAMES)
        return cls(
            generation_id=generation_id,
            sample_count=0,
            medians=tuple(Fraction(0) for _ in range(dim)),
            spreads=tuple(Fraction(1) for _ in range(dim)),
            zero_spread_features=FEATURE_NAMES,
        )


@dataclass(frozen=True)
class NormalizedHideRecord:
    """Standardized tanning sample carrying exact rational normalized channels."""

    tannery_drum: str
    hide_bundle: str
    sample_seq: int
    stage_ts: int
    shard_id: int
    scaled_features: tuple[Fraction, ...]
    shrink_temp_c: Fraction
    generation_id: int

    @property
    def canonical_key(self) -> tuple[str, str, int]:
        """Stable ordering key matching DrumHideSample."""
        return (self.tannery_drum, self.hide_bundle, self.sample_seq)


@dataclass(frozen=True)
class ScalingBatchResult:
    """Output of transforming a validated drum batch against an exact ScaleAnchor."""

    records: tuple[NormalizedHideRecord, ...]
    anchor: ScaleAnchor
    empty_batch_guarded: bool
    zero_spread_features: tuple[str, ...]

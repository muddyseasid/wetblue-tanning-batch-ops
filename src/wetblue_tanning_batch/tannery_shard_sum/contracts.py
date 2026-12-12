"""Contracts for exact rational sufficient statistics and withdrawal deltas."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from typing import Any

from wetblue_tanning_batch.drum_hide_ingest.contracts import FEATURE_NAMES


class ReducerError(RuntimeError):
    """Raised on invalid batch retraction, duplicate accumulation, or stale generation."""


@dataclass(frozen=True)
class RationalMoment:
    """Exact rational first- and second-order sufficient statistics."""

    count: int
    sum_x: tuple[Fraction, ...]
    sum_xx: tuple[Fraction, ...]
    sum_x_outer: tuple[tuple[Fraction, ...], ...]
    sum_y: Fraction
    sum_xy: tuple[Fraction, ...]
    sum_yy: Fraction

    @classmethod
    def zero(cls) -> RationalMoment:
        """Return an empty zero-count exact rational moment."""
        dim = len(FEATURE_NAMES)
        z = Fraction(0)
        return cls(
            count=0,
            sum_x=tuple(z for _ in range(dim)),
            sum_xx=tuple(z for _ in range(dim)),
            sum_x_outer=tuple(tuple(z for _ in range(dim)) for _ in range(dim)),
            sum_y=z,
            sum_xy=tuple(z for _ in range(dim)),
            sum_yy=z,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize exact rational numerators and denominators to JSON-safe dict."""
        return {
            "count": self.count,
            "sum_x": [f"{v.numerator}/{v.denominator}" for v in self.sum_x],
            "sum_xx": [f"{v.numerator}/{v.denominator}" for v in self.sum_xx],
            "sum_x_outer": [
                [f"{v.numerator}/{v.denominator}" for v in row] for row in self.sum_x_outer
            ],
            "sum_y": f"{self.sum_y.numerator}/{self.sum_y.denominator}",
            "sum_xy": [f"{v.numerator}/{v.denominator}" for v in self.sum_xy],
            "sum_yy": f"{self.sum_yy.numerator}/{self.sum_yy.denominator}",
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RationalMoment:
        """Deserialize exact rational moment from JSON-safe dict."""
        return cls(
            count=int(payload["count"]),
            sum_x=tuple(Fraction(v) for v in payload["sum_x"]),
            sum_xx=tuple(Fraction(v) for v in payload["sum_xx"]),
            sum_x_outer=tuple(
                tuple(Fraction(v) for v in row) for row in payload["sum_x_outer"]
            ),
            sum_y=Fraction(payload["sum_y"]),
            sum_xy=tuple(Fraction(v) for v in payload["sum_xy"]),
            sum_yy=Fraction(payload["sum_yy"]),
        )


@dataclass(frozen=True)
class ShardExactSummary:
    """Order- and batch-invariant exact rational summary across tanning drums."""

    generation_id: int
    total: RationalMoment
    per_drum: dict[str, RationalMoment]
    batch_keys: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary to JSON-safe dictionary for ledger persistence."""
        return {
            "generation_id": self.generation_id,
            "total": self.total.to_dict(),
            "per_drum": {
                drum: self.per_drum[drum].to_dict() for drum in sorted(self.per_drum.keys())
            },
            "batch_keys": list(self.batch_keys),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ShardExactSummary:
        """Restore ShardExactSummary from persisted ledger payload."""
        return cls(
            generation_id=int(payload["generation_id"]),
            total=RationalMoment.from_dict(payload["total"]),
            per_drum={
                drum: RationalMoment.from_dict(data)
                for drum, data in sorted(payload["per_drum"].items())
            },
            batch_keys=tuple(str(k) for k in payload.get("batch_keys", ())),
        )


@dataclass(frozen=True)
class QuantizedChannelStat:
    """10-decimal quantized readout for one tanning bath telemetry channel."""

    feature_name: str
    mean: Decimal
    variance: Decimal


@dataclass(frozen=True)
class WithdrawalDelta:
    """Exact rational delta subtracted when a late drum batch is retracted."""

    batch_key: str
    generation_id: int
    reason: str
    retracted_summary: ShardExactSummary

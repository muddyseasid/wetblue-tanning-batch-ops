"""Contracts for elastic-net shrinkage-temperature gradient stepping."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from typing import Any

from wetblue_tanning_batch.drum_hide_ingest.contracts import FEATURE_NAMES
from wetblue_tanning_batch.tannery_shard_sum.service import format_quantized_fraction


class GenerationFenceError(RuntimeError):
    """Raised when staging or committing gradients against a stale generation."""


@dataclass(frozen=True)
class ElasticNetConfig:
    """Hyperparameters for elastic-net gradient stepping and norm clipping."""

    base_lr: Fraction = Fraction(8, 100)
    decay_rate: Fraction = Fraction(15, 100)
    l1_lambda: Fraction = Fraction(2, 1000)
    l2_lambda: Fraction = Fraction(1, 100)
    max_grad_norm: Fraction = Fraction(5, 1)
    weight_precision_digits: int = 18
    readout_places: int = 10

    @classmethod
    def from_mapping(cls, payload: dict[str, Any]) -> ElasticNetConfig:
        """Build ElasticNetConfig from JSON configuration values."""
        return cls(
            base_lr=Fraction(str(payload.get("base_lr", "0.08"))),
            decay_rate=Fraction(str(payload.get("decay_rate", "0.15"))),
            l1_lambda=Fraction(str(payload.get("l1_lambda", "0.002"))),
            l2_lambda=Fraction(str(payload.get("l2_lambda", "0.01"))),
            max_grad_norm=Fraction(str(payload.get("max_grad_norm", "5.0"))),
        )


@dataclass(frozen=True)
class ElasticNetWeights:
    """Shrinkage-temperature regression weights and bias for a fenced generation."""

    generation_id: int
    step_index: int
    weights: tuple[Fraction, ...]
    bias: Fraction

    @classmethod
    def initial(cls, generation_id: int = 1, initial_bias: Fraction = Fraction(100)) -> ElasticNetWeights:
        """Create initial shrinkage-temperature weights centered at 100 C."""
        return cls(
            generation_id=generation_id,
            step_index=0,
            weights=tuple(Fraction(0) for _ in FEATURE_NAMES),
            bias=initial_bias,
        )

    def quantized_dict(self, places: int = 10) -> dict[str, Any]:
        """Return 10-decimal quantized weights for parity comparison and API readout."""
        return {
            "generation_id": self.generation_id,
            "step_index": self.step_index,
            "weights": {
                name: format_quantized_fraction(self.weights[idx], places)
                for idx, name in enumerate(FEATURE_NAMES)
            },
            "bias": format_quantized_fraction(self.bias, places),
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize exact rational weights for SQLite checkpoint storage."""
        return {
            "generation_id": self.generation_id,
            "step_index": self.step_index,
            "weights": [f"{w.numerator}/{w.denominator}" for w in self.weights],
            "bias": f"{self.bias.numerator}/{self.bias.denominator}",
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ElasticNetWeights:
        """Deserialize exact rational weights from SQLite checkpoint JSON."""
        return cls(
            generation_id=int(payload["generation_id"]),
            step_index=int(payload["step_index"]),
            weights=tuple(Fraction(item) for item in payload["weights"]),
            bias=Fraction(payload["bias"]),
        )


@dataclass(frozen=True)
class StagedGradientState:
    """Inspectable summary of currently staged micro-batch gradient data."""

    generation_id: int
    staged_microbatches: int
    staged_sample_count: int


@dataclass(frozen=True)
class StepReceipt:
    """Audit record for one committed elastic-net optimization step."""

    generation_id: int
    step_index: int
    sample_count: int
    microbatches_merged: int
    learning_rate: Decimal
    raw_grad_norm: Decimal
    clipped: bool
    weights_after: ElasticNetWeights
    gradient_readout: dict[str, str]

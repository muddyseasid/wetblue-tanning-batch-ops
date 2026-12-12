"""Contracts for grain-scald drift monitoring and liquor-recipe fencing."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any


class RecipeVersionFenceError(RuntimeError):
    """Raised when drift evaluation arrives with a mismatched recipe or generation."""


@dataclass(frozen=True)
class DriftPolicy:
    """Thresholds for outlier drum quarantine and cross-batch scald drift alerts."""

    quarantine_z_threshold: Decimal = Decimal("3.5")
    warn_drift_threshold: Decimal = Decimal("0.85")
    halt_drift_threshold: Decimal = Decimal("2.25")
    temperature_scale: Decimal = Decimal("1.0")
    baseline_shrink_temp_c: Decimal = Decimal("101.0")
    baseline_temp_spread_c: Decimal = Decimal("2.5")
    readout_places: int = 10

    @classmethod
    def from_mapping(cls, payload: dict[str, Any]) -> DriftPolicy:
        return cls(
            quarantine_z_threshold=Decimal(str(payload.get("quarantine_z_threshold", "3.5"))),
            warn_drift_threshold=Decimal(str(payload.get("warn_drift_threshold", "0.85"))),
            halt_drift_threshold=Decimal(str(payload.get("halt_drift_threshold", "2.25"))),
            temperature_scale=Decimal(str(payload.get("temperature_scale", "1.0"))),
        )


@dataclass(frozen=True)
class DrumWeightEntry:
    """Canonical stability weight assigned to a healthy active tanning drum."""

    tannery_drum: str
    sample_count: int
    stability_logit: Decimal
    normalized_weight: Decimal


@dataclass(frozen=True)
class QuarantineRecord:
    """Audit record for an outlier drum isolated from active weighting."""

    tannery_drum: str
    generation_id: int
    excursion_score: Decimal
    reason: str


@dataclass(frozen=True)
class DriftGateSnapshot:
    """Serializable drift gate evaluation for a fenced generation and recipe."""

    generation_id: int
    recipe_version: str
    gate_status: str
    drift_score: Decimal
    active_drums: tuple[DrumWeightEntry, ...]
    quarantined_drums: tuple[QuarantineRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation_id": self.generation_id,
            "recipe_version": self.recipe_version,
            "gate_status": self.gate_status,
            "drift_score": f"{self.drift_score:.10f}",
            "active_drums": [
                {
                    "tannery_drum": i.tannery_drum, "sample_count": i.sample_count,
                    "stability_logit": f"{i.stability_logit:.10f}",
                    "normalized_weight": f"{i.normalized_weight:.10f}",
                }
                for i in self.active_drums
            ],
            "quarantined_drums": [
                {
                    "tannery_drum": q.tannery_drum, "generation_id": q.generation_id,
                    "excursion_score": f"{q.excursion_score:.10f}", "reason": q.reason,
                }
                for q in self.quarantined_drums
            ],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> DriftGateSnapshot:
        return cls(
            generation_id=int(payload["generation_id"]),
            recipe_version=str(payload["recipe_version"]),
            gate_status=str(payload["gate_status"]),
            drift_score=Decimal(str(payload["drift_score"])),
            active_drums=tuple(
                DrumWeightEntry(str(i["tannery_drum"]), int(i["sample_count"]), Decimal(str(i["stability_logit"])), Decimal(str(i["normalized_weight"])))
                for i in payload.get("active_drums", [])
            ),
            quarantined_drums=tuple(
                QuarantineRecord(str(q["tannery_drum"]), int(q["generation_id"]), Decimal(str(q["excursion_score"])), str(q["reason"]))
                for q in payload.get("quarantined_drums", [])
            ),
        )

    @classmethod
    def empty(cls, generation_id: int, recipe_version: str) -> DriftGateSnapshot:
        return cls(generation_id, recipe_version, "PASS", Decimal("0.0000000000"), (), ())

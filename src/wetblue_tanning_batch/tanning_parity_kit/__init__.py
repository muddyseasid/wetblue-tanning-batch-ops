"""Six-mode parity verifier, rollback fault-replay harness, and linear-memory benchmark."""

from wetblue_tanning_batch.tanning_parity_kit.contracts import (
    BenchMetrics,
    FaultReplayReport,
    ParityModeResult,
    SixModeParityReport,
)
from wetblue_tanning_batch.tanning_parity_kit.service import (
    TanningParityHarness,
    generate_tanning_dataset,
    inject_faulty_and_padded_frames,
)

__all__ = [
    "BenchMetrics",
    "FaultReplayReport",
    "ParityModeResult",
    "SixModeParityReport",
    "TanningParityHarness",
    "generate_tanning_dataset",
    "inject_faulty_and_padded_frames",
]

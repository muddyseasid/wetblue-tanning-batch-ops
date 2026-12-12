"""Exact rational shard accumulation, merging, readout quantization, and retraction."""

from __future__ import annotations

from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from fractions import Fraction
from typing import Any, Iterable, Sequence

from wetblue_tanning_batch.chrome_shrink_scale.contracts import NormalizedHideRecord
from wetblue_tanning_batch.drum_hide_ingest.contracts import FEATURE_NAMES
from wetblue_tanning_batch.tannery_shard_sum.contracts import (
    QuantizedChannelStat,
    RationalMoment,
    ReducerError,
    ShardExactSummary,
    WithdrawalDelta,
)


def quantize_fraction(value: Fraction, places: int = 10) -> Decimal:
    """Convert an exact Fraction to a fixed-decimal readout with round-half-even."""
    with localcontext() as ctx:
        ctx.prec = max(40, places + 24)
        ctx.rounding = ROUND_HALF_EVEN
        dec_val = Decimal(value.numerator) / Decimal(value.denominator)
        result = dec_val.quantize(Decimal(10) ** (-places), rounding=ROUND_HALF_EVEN)
        return Decimal("0." + "0" * places) if result == 0 else result


def format_quantized_fraction(value: Fraction, places: int = 10) -> str:
    """Format an exact Fraction as a fixed-point decimal string without scientific notation."""
    return f"{quantize_fraction(value, places):.{places}f}"


def _moment_from_record(rec: NormalizedHideRecord) -> RationalMoment:
    x, y, dim = rec.scaled_features, rec.shrink_temp_c, len(FEATURE_NAMES)
    outer = tuple(tuple(x[r] * x[c] for c in range(dim)) for r in range(dim))
    return RationalMoment(1, x, tuple(v * v for v in x), outer, y, tuple(v * y for v in x), y * y)


def _combine_moments(left: RationalMoment, right: RationalMoment, sign: int) -> RationalMoment:
    if right.count == 0:
        return left
    if sign > 0 and left.count == 0:
        return right
    if sign < 0 and left.count < right.count:
        raise ReducerError(f"Cannot retract {right.count} samples from accumulator holding {left.count}")
    dim = len(FEATURE_NAMES)
    return RationalMoment(
        count=left.count + sign * right.count,
        sum_x=tuple(left.sum_x[i] + sign * right.sum_x[i] for i in range(dim)),
        sum_xx=tuple(left.sum_xx[i] + sign * right.sum_xx[i] for i in range(dim)),
        sum_x_outer=tuple(
            tuple(left.sum_x_outer[r][c] + sign * right.sum_x_outer[r][c] for c in range(dim))
            for r in range(dim)
        ),
        sum_y=left.sum_y + sign * right.sum_y,
        sum_xy=tuple(left.sum_xy[i] + sign * right.sum_xy[i] for i in range(dim)),
        sum_yy=left.sum_yy + sign * right.sum_yy,
    )


class TanneryShardReducer:
    """Accumulates exact rational sufficient statistics invariant to order and sharding."""

    def __init__(self, generation_id: int = 1, quantize_places: int = 10) -> None:
        self._generation_id = generation_id
        self._quantize_places = quantize_places
        self._total = RationalMoment.zero()
        self._per_drum: dict[str, RationalMoment] = {}
        self._batch_summaries: dict[str, ShardExactSummary] = {}
        self._withdrawn_keys: set[str] = set()

    @property
    def generation_id(self) -> int:
        return self._generation_id

    @property
    def active_batch_keys(self) -> tuple[str, ...]:
        return tuple(sorted(self._batch_summaries.keys()))

    def advance_generation_fence(self, generation_id: int) -> None:
        """Advance active generation fence after a committed batch without clearing history."""
        self._generation_id = generation_id

    def reset_generation(self, generation_id: int) -> None:
        """Clear accumulated moments and re-fence reducer on generation rollback."""
        self._generation_id = generation_id
        self._total = RationalMoment.zero()
        self._per_drum.clear()
        self._batch_summaries.clear()
        self._withdrawn_keys.clear()

    def reduce_records(
        self, records: Sequence[NormalizedHideRecord], batch_key: str | None = None, generation_id: int | None = None
    ) -> ShardExactSummary:
        """Pure exact rational reduction over normalized records."""
        target_gen = self._generation_id if generation_id is None else generation_id
        total = RationalMoment.zero()
        per_drum: dict[str, RationalMoment] = {}
        for rec in sorted(records, key=lambda r: r.canonical_key):
            moment = _moment_from_record(rec)
            total = _combine_moments(total, moment, 1)
            per_drum[rec.tannery_drum] = _combine_moments(
                per_drum.get(rec.tannery_drum, RationalMoment.zero()), moment, 1
            )
        return ShardExactSummary(
            generation_id=target_gen,
            total=total,
            per_drum={k: per_drum[k] for k in sorted(per_drum.keys())},
            batch_keys=(batch_key,) if batch_key else (),
        )

    def merge_summaries(
        self, summaries: Iterable[ShardExactSummary], generation_id: int | None = None
    ) -> ShardExactSummary:
        """Algebraically merge partial shard or micro-batch summaries in exact Q."""
        target_gen = self._generation_id if generation_id is None else generation_id
        total = RationalMoment.zero()
        per_drum: dict[str, RationalMoment] = {}
        keys: list[str] = []
        for summary in summaries:
            total = _combine_moments(total, summary.total, 1)
            for drum_id, moment in summary.per_drum.items():
                per_drum[drum_id] = _combine_moments(per_drum.get(drum_id, RationalMoment.zero()), moment, 1)
            keys.extend(summary.batch_keys)
        return ShardExactSummary(
            target_gen, total, {k: per_drum[k] for k in sorted(per_drum.keys())}, tuple(sorted(set(keys)))
        )

    def accumulate_batch(
        self, batch_key: str, records: Sequence[NormalizedHideRecord], generation_id: int | None = None
    ) -> ShardExactSummary:
        """Accumulate a keyed batch into running state so exact retraction is possible."""
        target_gen = self._generation_id if generation_id is None else generation_id
        if target_gen != self._generation_id:
            raise ReducerError(f"Stale reducer generation {target_gen}; active is {self._generation_id}")
        if batch_key in self._batch_summaries:
            raise ReducerError(f"Batch key '{batch_key}' already accumulated")
        if batch_key in self._withdrawn_keys:
            raise ReducerError(f"Batch key '{batch_key}' was already withdrawn")

        batch_summary = self.reduce_records(records, batch_key=batch_key, generation_id=target_gen)
        self._batch_summaries[batch_key] = batch_summary
        self._total = _combine_moments(self._total, batch_summary.total, 1)
        for drum_id, moment in batch_summary.per_drum.items():
            self._per_drum[drum_id] = _combine_moments(self._per_drum.get(drum_id, RationalMoment.zero()), moment, 1)
        return batch_summary

    def retract_batch(self, batch_key: str, reason: str = "late_drum_withdrawal") -> WithdrawalDelta:
        """Subtract exact rational moments of a previously accumulated batch."""
        if batch_key in self._withdrawn_keys:
            raise ReducerError(f"Batch key '{batch_key}' has already been retracted")
        batch_summary = self._batch_summaries.pop(batch_key, None)
        if batch_summary is None:
            raise ReducerError(f"Batch key '{batch_key}' not found in active reducer")

        self._total = _combine_moments(self._total, batch_summary.total, -1)
        for drum_id, moment in batch_summary.per_drum.items():
            updated = _combine_moments(self._per_drum.get(drum_id, RationalMoment.zero()), moment, -1)
            if updated.count == 0:
                self._per_drum.pop(drum_id, None)
            else:
                self._per_drum[drum_id] = updated
        self._withdrawn_keys.add(batch_key)
        return WithdrawalDelta(batch_key, self._generation_id, reason, batch_summary)

    def current_summary(self) -> ShardExactSummary:
        """Return cumulative exact summary over all active accumulated batches."""
        return ShardExactSummary(
            self._generation_id,
            self._total,
            {k: self._per_drum[k] for k in sorted(self._per_drum.keys())},
            self.active_batch_keys,
        )

    def quantized_readout(self, summary: ShardExactSummary | None = None) -> dict[str, Any]:
        """Quantize exact rational means and variances to 10-decimal strings."""
        target = summary or self.current_summary()
        moment, places = target.total, self._quantize_places
        if moment.count == 0:
            zero_dec = quantize_fraction(Fraction(0), places)
            zero_str = f"{zero_dec:.{places}f}"
            stats = [QuantizedChannelStat(name, zero_dec, zero_dec) for name in FEATURE_NAMES]
            return {
                "generation_id": target.generation_id, "count": 0, "shrink_temp_mean": zero_str,
                "channels": {s.feature_name: {"mean": zero_str, "variance": zero_str} for s in stats},
                "drum_counts": {},
            }

        n = Fraction(moment.count)
        channels_out: dict[str, dict[str, str]] = {}
        for idx, name in enumerate(FEATURE_NAMES):
            mean_f = moment.sum_x[idx] / n
            var_f = max(Fraction(0), (moment.sum_xx[idx] / n) - (mean_f * mean_f))
            channels_out[name] = {
                "mean": format_quantized_fraction(mean_f, places),
                "variance": format_quantized_fraction(var_f, places),
            }
        return {
            "generation_id": target.generation_id, "count": moment.count,
            "shrink_temp_mean": format_quantized_fraction(moment.sum_y / n, places),
            "channels": channels_out,
            "drum_counts": {drum: m.count for drum, m in sorted(target.per_drum.items())},
        }

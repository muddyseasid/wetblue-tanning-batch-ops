"""Median-centered, shift-invariant feature scaling with zero-spread and empty guards."""

from __future__ import annotations

from decimal import Decimal, localcontext
from fractions import Fraction
from typing import Sequence

from wetblue_tanning_batch.chrome_shrink_scale.contracts import (
    NormalizedHideRecord,
    ScaleAnchor,
    ScalingBatchResult,
    ScalingFenceError,
    ScalingPolicy,
)
from wetblue_tanning_batch.drum_hide_ingest.contracts import (
    FEATURE_NAMES,
    DrumHideSample,
)


def exact_median(values: Sequence[Fraction]) -> Fraction:
    """Compute exact rational median on a non-empty sequence."""
    if not values:
        return Fraction(0)
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def exact_rational_sqrt(value: Fraction, precision_digits: int = 18) -> Fraction:
    """Compute a high-precision deterministic rational square root."""
    if value <= 0:
        return Fraction(0)
    with localcontext() as ctx:
        ctx.prec = max(28, precision_digits + 12)
        dec_val = Decimal(value.numerator) / Decimal(value.denominator)
        root_dec = dec_val.sqrt()
        quantum = Decimal(10) ** (-precision_digits)
        quantized = root_dec.quantize(quantum)
        return Fraction(quantized)


class ChromeShrinkScaler:
    """Fits and applies offset-invariant median-centered scaling across drum batches."""

    def __init__(
        self,
        policy: ScalingPolicy | None = None,
        generation_id: int = 1,
    ) -> None:
        self._policy = policy or ScalingPolicy()
        self._generation_id = generation_id
        self._anchor: ScaleAnchor | None = None

    @property
    def generation_id(self) -> int:
        """Return currently fenced generation ID."""
        return self._generation_id

    @property
    def active_anchor(self) -> ScaleAnchor | None:
        """Return currently bound ScaleAnchor, if fitted."""
        return self._anchor

    def reset_to_generation(
        self,
        generation_id: int,
        anchor: ScaleAnchor | None = None,
    ) -> None:
        """Atomically re-fence scaler state and replace or clear cached anchor."""
        self._generation_id = generation_id
        if anchor is None:
            self._anchor = None
        else:
            self._anchor = ScaleAnchor(
                generation_id=generation_id,
                sample_count=anchor.sample_count,
                medians=anchor.medians,
                spreads=anchor.spreads,
                zero_spread_features=anchor.zero_spread_features,
            )

    def fit_anchor(
        self,
        samples: Sequence[DrumHideSample],
        generation_id: int | None = None,
        bind: bool = True,
    ) -> ScaleAnchor:
        """Fit an exact median-centered ScaleAnchor immune to large baseline offsets."""
        target_gen = self._generation_id if generation_id is None else generation_id
        if target_gen != self._generation_id:
            raise ScalingFenceError(
                f"Stale scaling fit for generation {target_gen}; active is {self._generation_id}"
            )

        if not samples:
            anchor = ScaleAnchor.neutral(target_gen)
            if bind:
                self._anchor = anchor
            return anchor

        dim = len(FEATURE_NAMES)
        medians: list[Fraction] = []
        spreads: list[Fraction] = []
        zero_spreads: list[str] = []

        for col_idx in range(dim):
            column = [sample.features[col_idx] for sample in samples]
            med = exact_median(column)
            medians.append(med)
            # Subtract exact median first so huge constant offsets cancel completely.
            abs_devs = [abs(val - med) for val in column]
            mad = exact_median(abs_devs)
            scaled_mad = mad * self._policy.mad_scale_factor

            if scaled_mad >= self._policy.min_spread:
                spreads.append(scaled_mad)
            else:
                # Fall back to exact RMS of median-centered residuals for tied medians.
                sum_sq = sum((val - med) * (val - med) for val in column)
                mean_sq = sum_sq / Fraction(len(column))
                rms = exact_rational_sqrt(mean_sq, self._policy.sqrt_precision_digits)
                if rms >= self._policy.min_spread:
                    spreads.append(rms)
                else:
                    spreads.append(Fraction(1))
                    zero_spreads.append(FEATURE_NAMES[col_idx])

        anchor = ScaleAnchor(
            generation_id=target_gen,
            sample_count=len(samples),
            medians=tuple(medians),
            spreads=tuple(spreads),
            zero_spread_features=tuple(zero_spreads),
        )
        if bind:
            self._anchor = anchor
        return anchor

    def transform(
        self,
        samples: Sequence[DrumHideSample],
        anchor: ScaleAnchor | None = None,
        generation_id: int | None = None,
    ) -> ScalingBatchResult:
        """Standardize samples with a fixed anchor for exact micro/full-batch parity."""
        target_gen = self._generation_id if generation_id is None else generation_id
        if target_gen != self._generation_id:
            raise ScalingFenceError(
                f"Stale scaling transform for generation {target_gen}; active is {self._generation_id}"
            )

        chosen = anchor or self._anchor
        if chosen is None:
            chosen = self.fit_anchor(samples, generation_id=target_gen, bind=True)

        if not samples:
            return ScalingBatchResult(
                records=(),
                anchor=chosen,
                empty_batch_guarded=True,
                zero_spread_features=chosen.zero_spread_features,
            )

        zero_set = set(chosen.zero_spread_features)
        normalized: list[NormalizedHideRecord] = []
        for sample in sorted(samples, key=lambda s: s.canonical_key):
            scaled_vals: list[Fraction] = []
            for idx, name in enumerate(FEATURE_NAMES):
                if name in zero_set or chosen.spreads[idx] < self._policy.min_spread:
                    scaled_vals.append(Fraction(0))
                else:
                    centered = sample.features[idx] - chosen.medians[idx]
                    scaled_vals.append(centered / chosen.spreads[idx])
            normalized.append(
                NormalizedHideRecord(
                    tannery_drum=sample.tannery_drum,
                    hide_bundle=sample.hide_bundle,
                    sample_seq=sample.sample_seq,
                    stage_ts=sample.stage_ts,
                    shard_id=sample.shard_id,
                    scaled_features=tuple(scaled_vals),
                    shrink_temp_c=sample.shrink_temp_c,
                    generation_id=target_gen,
                )
            )

        return ScalingBatchResult(
            records=tuple(normalized),
            anchor=chosen,
            empty_batch_guarded=False,
            zero_spread_features=chosen.zero_spread_features,
        )

    def fit_and_transform(
        self,
        samples: Sequence[DrumHideSample],
        generation_id: int | None = None,
    ) -> ScalingBatchResult:
        """Fit a fresh ScaleAnchor on samples and transform them in one step."""
        anchor = self.fit_anchor(samples, generation_id=generation_id, bind=True)
        return self.transform(samples, anchor=anchor, generation_id=generation_id)

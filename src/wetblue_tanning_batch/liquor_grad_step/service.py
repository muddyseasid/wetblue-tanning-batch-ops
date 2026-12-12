"""Elastic-net micro-batch gradient accumulation, clipping, decay, and rollback wipe."""

from __future__ import annotations

from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from fractions import Fraction

from wetblue_tanning_batch.drum_hide_ingest.contracts import FEATURE_NAMES
from wetblue_tanning_batch.liquor_grad_step.contracts import (
    ElasticNetConfig,
    ElasticNetWeights,
    GenerationFenceError,
    StagedGradientState,
    StepReceipt,
)
from wetblue_tanning_batch.tannery_shard_sum.contracts import RationalMoment, ShardExactSummary
from wetblue_tanning_batch.tannery_shard_sum.service import (
    format_quantized_fraction,
    quantize_fraction,
)


def soft_threshold(value: Fraction, threshold: Fraction) -> Fraction:
    """Proximal L1 soft-thresholding operator in exact rational arithmetic."""
    if threshold <= 0:
        return value
    if value > threshold:
        return value - threshold
    if value < -threshold:
        return value + threshold
    return Fraction(0)


def _round_fraction_fixed(value: Fraction, digits: int) -> Fraction:
    with localcontext() as ctx:
        ctx.prec = max(40, digits + 16)
        ctx.rounding = ROUND_HALF_EVEN
        dec = Decimal(value.numerator) / Decimal(value.denominator)
        return Fraction(dec.quantize(Decimal(10) ** (-digits), rounding=ROUND_HALF_EVEN))


def _rational_l2_norm(vector: tuple[Fraction, ...], digits: int) -> Fraction:
    sum_sq = sum(v * v for v in vector)
    if sum_sq <= 0:
        return Fraction(0)
    with localcontext() as ctx:
        ctx.prec = max(44, digits + 20)
        root = (Decimal(sum_sq.numerator) / Decimal(sum_sq.denominator)).sqrt()
        return Fraction(root.quantize(Decimal(10) ** (-digits), rounding=ROUND_HALF_EVEN))


def _merge_moments(left: RationalMoment, right: RationalMoment) -> RationalMoment:
    if right.count == 0:
        return left
    if left.count == 0:
        return right
    dim = len(FEATURE_NAMES)
    return RationalMoment(
        left.count + right.count,
        tuple(left.sum_x[i] + right.sum_x[i] for i in range(dim)),
        tuple(left.sum_xx[i] + right.sum_xx[i] for i in range(dim)),
        tuple(tuple(left.sum_x_outer[r][c] + right.sum_x_outer[r][c] for c in range(dim)) for r in range(dim)),
        left.sum_y + right.sum_y,
        tuple(left.sum_xy[i] + right.sum_xy[i] for i in range(dim)),
        left.sum_yy + right.sum_yy,
    )


class LiquorGradientStepper:
    """Stages micro-batch summaries and applies batch-invariant elastic-net updates."""

    def __init__(
        self, config: ElasticNetConfig | None = None, initial_weights: ElasticNetWeights | None = None
    ) -> None:
        self._config = config or ElasticNetConfig()
        self._weights = initial_weights or ElasticNetWeights.initial(generation_id=1)
        self._generation_id = self._weights.generation_id
        self._staged_moment = RationalMoment.zero()
        self._staged_microbatches = 0

    @property
    def generation_id(self) -> int:
        return self._generation_id

    @property
    def weights(self) -> ElasticNetWeights:
        return self._weights

    @property
    def staged_state(self) -> StagedGradientState:
        return StagedGradientState(self._generation_id, self._staged_microbatches, self._staged_moment.count)

    def stage_summary(self, summary: ShardExactSummary, generation_id: int | None = None) -> StagedGradientState:
        """Accumulate exact sufficient statistics for a micro-batch under generation fence."""
        target_gen = summary.generation_id if generation_id is None else generation_id
        if target_gen != self._generation_id:
            raise GenerationFenceError(f"Stale gradient stage for gen {target_gen}; active is {self._generation_id}")
        if summary.total.count > 0:
            self._staged_moment = _merge_moments(self._staged_moment, summary.total)
            self._staged_microbatches += 1
        return self.staged_state

    def compute_staged_gradients(self) -> tuple[tuple[Fraction, ...], Fraction]:
        """Compute exact MSE + L2 gradients from staged micro-batch sufficient statistics."""
        moment, dim = self._staged_moment, len(FEATURE_NAMES)
        if moment.count == 0:
            return (tuple(Fraction(0) for _ in range(dim)), Fraction(0))
        n, w, b = Fraction(moment.count), self._weights.weights, self._weights.bias
        grad_w = tuple(
            (sum(moment.sum_x_outer[r][c] * w[c] for c in range(dim)) + b * moment.sum_x[r] - moment.sum_xy[r]) / n
            + self._config.l2_lambda * w[r]
            for r in range(dim)
        )
        grad_b = (sum(moment.sum_x[i] * w[i] for i in range(dim)) + b * n - moment.sum_y) / n
        return (grad_w, grad_b)

    def commit_step(
        self, generation_id: int | None = None, advance_generation_id: int | None = None
    ) -> StepReceipt:
        """Apply norm-clipped, stage-decayed elastic-net step and clear staged buffers."""
        target_gen = self._generation_id if generation_id is None else generation_id
        if target_gen != self._generation_id:
            raise GenerationFenceError(f"Stale gradient commit for gen {target_gen}; active is {self._generation_id}")

        places, digits = self._config.readout_places, self._config.weight_precision_digits
        lr = self._config.base_lr / (Fraction(1) + self._config.decay_rate * Fraction(self._weights.step_index))
        next_gen = self._generation_id if advance_generation_id is None else advance_generation_id
        sample_count, merged = self._staged_moment.count, self._staged_microbatches

        if sample_count == 0:
            self._generation_id = next_gen
            self._weights = ElasticNetWeights(next_gen, self._weights.step_index, self._weights.weights, self._weights.bias)
            zero_str = format_quantized_fraction(Fraction(0), places)
            return StepReceipt(
                next_gen, self._weights.step_index, 0, 0, quantize_fraction(lr, places),
                quantize_fraction(Fraction(0), places), False, self._weights,
                {**{n: zero_str for n in FEATURE_NAMES}, "bias": zero_str},
            )

        grad_w, grad_b = self.compute_staged_gradients()
        raw_norm = _rational_l2_norm(grad_w + (grad_b,), digits)
        clipped = raw_norm > self._config.max_grad_norm and raw_norm > 0
        scale = (self._config.max_grad_norm / raw_norm) if clipped else Fraction(1)
        eff_w, eff_b = tuple(g * scale for g in grad_w), grad_b * scale

        l1_thresh = lr * self._config.l1_lambda
        updated_w = tuple(
            _round_fraction_fixed(soft_threshold(self._weights.weights[i] - lr * eff_w[i], l1_thresh), digits)
            for i in range(len(FEATURE_NAMES))
        )
        updated_b = _round_fraction_fixed(self._weights.bias - lr * eff_b, digits)

        self._generation_id = next_gen
        self._weights = ElasticNetWeights(next_gen, self._weights.step_index + 1, updated_w, updated_b)
        self._staged_moment, self._staged_microbatches = RationalMoment.zero(), 0
        grad_out = {n: format_quantized_fraction(eff_w[i], places) for i, n in enumerate(FEATURE_NAMES)}
        grad_out["bias"] = format_quantized_fraction(eff_b, places)
        return StepReceipt(
            next_gen, self._weights.step_index, sample_count, merged,
            quantize_fraction(lr, places), quantize_fraction(raw_norm, places), clipped, self._weights, grad_out,
        )

    def rollback_to(self, new_generation_id: int, restored_weights: ElasticNetWeights) -> int:
        """Atomically restore weights, update generation fence, and wipe staged gradients."""
        wiped = self._staged_microbatches
        self._staged_moment, self._staged_microbatches = RationalMoment.zero(), 0
        self._generation_id = new_generation_id
        self._weights = ElasticNetWeights(
            new_generation_id, restored_weights.step_index, restored_weights.weights, restored_weights.bias
        )
        return wiped

    def predict_shrink_temp(self, scaled_features: tuple[Fraction, ...]) -> Fraction:
        """Predict wet-blue shrinkage temperature in exact rational arithmetic."""
        return sum(self._weights.weights[i] * scaled_features[i] for i in range(len(FEATURE_NAMES))) + self._weights.bias

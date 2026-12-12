# System Design: Wet-Blue Chrome Tanning Batch Engine

## 1. Domain Problem and Execution Guarantees

In industrial wet-blue leather chrome tanning, rotating drums process hides through pickling, chrome penetration, and basification stages. Boil-test shrinkage temperature (`shrink_temp_c`, typically 95-108 C) depends sensitively on five bath telemetry channels: `bath_ph`, `cr2o3_offer_pct`, `float_ratio`, `drum_rpm`, and `liquor_temp_c`.

Operational telemetry arrives irregularly across multiple drums, network partitions, padded PLC frames, and late lab rejections. Naive floating-point batch aggregation breaks down when:

- Records arrive one-by-one, in micro-batches, out of order, or partitioned across worker shards.
- Sensor baselines carry large constant offsets (for example, shifted pressure/temperature gauges).
- Padded frame slots, non-finite probe spikes, or post-cutoff basification readings slip into training batches.
- Late contaminated drums must be withdrawn or model generations rolled back while stale workers still submit updates.

This engine guarantees exact execution-mode invariance across six processing modes and atomic cross-component state fencing on rollback.

## 2. Module Topology and Strict DAG

All seven domain packages reside under `src/wetblue_tanning_batch/` and communicate strictly through package `__init__.py`, `contracts.py`, and `service.py` boundaries with zero cyclic imports:

```
drum_hide_ingest
      |
      v
chrome_shrink_scale
      |
      v
tannery_shard_sum
    /       \
   v         v
liquor_grad_step   scald_drift_gate
    \       /
     v     v
  hide_ckpt_ledger
         |
         v
  tanning_parity_kit
```

Top-level `pipeline.py` coordinates the seven packages, `http_api.py` wraps request dispatch over `ThreadingHTTPServer`, and `cli.py` exposes operator commands.

## 3. Core Numerical and State Architecture

### Exact Rational Accumulation and Quantized Readout
`tannery_shard_sum` represents first-order sums, squared norms, target sums, and the 5x5 feature outer-product matrix as exact `fractions.Fraction` values. Because rational addition is strictly associative and commutative, merging partial summaries from single items, micro-batches, shuffled batches, or sharded workers yields algebraically identical sufficient statistics. Boundary readouts quantize exact rationals to 10-decimal `Decimal` values using round-half-even.

### Shift-Invariant Median-Centered Scaling
`chrome_shrink_scale` converts valid readings to exact rationals, computes exact channel medians, subtracts the median before measuring spread (median absolute deviation with exact RMS fallback for tied medians), and guards zero-spread or empty batches against division by zero. Fitting a `ScaleAnchor` per generation ensures identical per-record standardization across micro-batch and full-batch paths.

### Exact Staged Elastic-Net Gradient Stepping
Because squared-error gradients for a frozen weight vector are linear in `(count, sum_x, sum_x_outer, sum_y, sum_xy)`, `liquor_grad_step` stages exact sufficient statistics across micro-batches and computes identical unclipped gradients, norm-clipped gradients, stage-decayed steps, and L1 proximal soft-threshold updates regardless of batch chunking.

### Max-Shifted Drum Normalization and Outlier Quarantine
`scald_drift_gate` sorts drum entries canonically, evaluates channel excursion scores to quarantine extreme outlier drums before aggregation, and shifts thermal stability logits by the maximum finite logit before high-precision exponentiation so weights remain strictly finite and sum to `1.0` even for extreme logit magnitudes.

### SQLite WAL Checkpoint Ledger and Cross-Component Fencing
`hide_ckpt_ledger` persists `tanning_generations`, `drum_receipts`, and `withdrawn_drums` under SQLite WAL mode (`PRAGMA journal_mode=WAL`). Every write executes inside an explicit `BEGIN IMMEDIATE` transaction checking the caller's expected generation ID and payload digest. When a rollback executes, the ledger restores the target generation's snapshot under a monotonically advancing fence generation ID, marks intermediate generations and receipts rolled back, and `pipeline.py` atomically resets and re-fences `chrome_shrink_scale`, `tannery_shard_sum`, `liquor_grad_step` (wiping staged micro-batch gradients), and `scald_drift_gate`.

## 4. Phase-2 Extension Points

1. **Multi-Site Ledger Sync**: Add an optional replication log exporter on `hide_ckpt_ledger` to reconcile drum receipts across geographically separate tanneries.
2. **Nonlinear Hide-Thickness Basis**: Extend `chrome_shrink_scale` with optional spline basis expansion adapters for split vs. full-grain hide lots.
3. **Direct PLC Stream Transport**: Add an ingestion adapter translating industrial Modbus/OPC-UA frame buffers into `RawDrumTelemetry` records for `drum_hide_ingest`.

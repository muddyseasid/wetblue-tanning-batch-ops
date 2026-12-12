# Technical Specification: `wetblue_tanning_batch`

## 1. Telemetry Input Contract

Each raw drum telemetry frame provides:

| Field | Type | Constraints |
| --- | --- | --- |
| `tannery_drum` | `str` | Non-empty drum identifier (for example `DRUM-01`) |
| `hide_bundle` | `str` | Non-empty hide lot identifier (for example `LOT-A04`) |
| `sample_seq` | `int` | Non-negative sequence number within `(tannery_drum, hide_bundle)` |
| `stage_ts` | `int` | Monotonic tanning stage timestamp in seconds; filtered if `stage_ts > cutoff_ts` |
| `bath_ph` | `float \| str` | Finite numeric reading, outside sentinel bounds |
| `cr2o3_offer_pct` | `float \| str` | Finite numeric reading, outside sentinel bounds |
| `float_ratio` | `float \| str` | Finite numeric reading, outside sentinel bounds |
| `drum_rpm` | `float \| str` | Finite numeric reading, outside sentinel bounds |
| `liquor_temp_c` | `float \| str` | Finite numeric reading, outside sentinel bounds |
| `shrink_temp_c` | `float \| str` | Finite target shrinkage temperature in C |
| `is_padded` | `bool` | Optional frame padding flag; `True` records are excluded |
| `mask_flag` | `int` | Optional validity mask (`1` valid, `0` excluded) |

## 2. Numerical Invariants

1. **Six-Mode Execution Parity**: Running identical valid samples through `single`, `micro`, `full`, `shuffled`, `sharded`, and `padded` modes MUST yield `0.0000000000` maximum absolute difference across quantized channel means, shrinkage-temperature weights, bias, and drift weights.
2. **Large-Offset Shift Invariance**: Adding a constant offset (such as `10^9`) to any feature channel MUST leave median-centered standardized outputs unchanged.
3. **Zero-Spread & Empty-Batch Safety**: Constant feature channels produce standardized value `0` with `zero_spread_features` recorded; empty valid batches complete without `ZeroDivisionError`.
4. **Causal Cutoff Isolation**: Records with `stage_ts > cutoff_ts` are excluded prior to scaling, reduction, gradient staging, and drift monitoring.
5. **Extreme Logit Stability**: Drum stability logits at `+10000` or `-10000` yield finite non-negative normalized weights summing to `1.0000000000`.
6. **Exact Late Withdrawal**: Withdrawing a committed `batch_key` subtracts its exact rational moments so cumulative state matches never having ingested that batch, and rejects repeated withdrawals.
7. **Atomic Rollback Fencing**: Rolling back from generation `G_cur` to `G_target` advances the active fence generation `G_next = max_gen + 1`, restores `G_target` weights/anchor/drift state, wipes all staged gradients, and rejects subsequent commits referencing stale `G_cur` or superseded generations.

## 3. SQLite Persistence Schema

- `tanning_generations`: Stores generation snapshots (`generation_id`, `parent_generation_id`, `restored_from_generation_id`, `recipe_version`, `step_index`, `weights_json`, `scale_anchor_json`, `drift_snapshot_json`, `status`, `created_seq`, `notes`).
- `drum_receipts`: Stores idempotent commit receipts (`batch_key`, `generation_id`, `payload_digest`, `sample_count`, `summary_json`, `status`, `committed_seq`). Duplicate `batch_key` with matching digest returns `replayed=True`; mismatched digest raises a conflict error.
- `withdrawn_drums`: Records retracted batch keys (`withdrawal_id`, `batch_key`, `generation_id`, `reason`, `delta_json`, `withdrawn_seq`).

## 4. Operational Interfaces

### CLI Subcommands
- `python3 -m wetblue_tanning_batch demo [--db-path PATH]`
- `python3 -m wetblue_tanning_batch bench [--items N] [--batches B]`
- `python3 -m wetblue_tanning_batch fault-replay [--items N]`
- `python3 -m wetblue_tanning_batch serve [--host HOST] [--port PORT] [--db-path PATH]`

### HTTP Status Codes
- `200 OK`: Successful health check, route listing, checkpoint read, idempotent replay, rollback, or parity run.
- `201 Created`: Newly committed drum batch receipt.
- `400 Bad Request`: Malformed JSON or invalid payload parameters.
- `404 Not Found`: Unknown route or unknown target generation / batch key.
- `409 Conflict`: Stale generation fence, recipe version mismatch, or batch-key payload conflict.

## 5. Planned Phase-2 Gaps (Non-Blocking)

- Authenticated multi-tenant operator RBAC on HTTP write endpoints.
- Background compaction of historical rolled-back generation JSON snapshots.
- Export adapters for external laboratory LIMS shrinkage-temperature certificates.

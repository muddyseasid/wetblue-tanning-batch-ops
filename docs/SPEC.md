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
8. **Return Isolation and Lazy Estimation Resume**: Confirming a drum return (`POST /api/v1/drums/withdraw` or `pipeline.withdraw_batch`) immediately applies the exact rational delta and records a persistent `PENDING_REPAIR` boundary job with a written basis. The returned hides never enter the next drum estimate: at the first subsequent commit boundary the surviving committed batches are replayed through the same exact scaling/gradient/drift path from genesis (`targeted_survivor_lineage_replay`) inside the configured batch/sample/time/memory budgets and persisted as one repair fence generation. The triggering commit receipt carries `retraction_repair` / `estimation_recovery` (state `ESTIMATION_RESUMED`, `boundary_version`, `restored_version`, `new_profile_epoch`, replayed counts, measured metrics, and Chinese/English basis lines and codes). A verbatim retry of an old batch key with the same digest always returns its original immutable receipt (`replayed=True`) and never consumes or triggers the repair.
9. **Rollback–Withdrawal Composition**: A rollback to `G_target` also excludes every confirmed withdrawal whose receipt generation lies inside the restored snapshot: the corrected prefix lineage is rebuilt without those batch keys and reported in the rollback receipt's `withdrawal_recovery` block. Withdrawals whose batches were already discarded by the snapshot rollback need no extra replay.
10. **Recovery Resource Envelope**: Targeted replay uses archived validated samples and persisted exact summaries only (never a raw full re-ingest). Default budgets are 2000 replay batches / 20000 samples / 5000 ms / 32768 KiB peak (`config/defaults.json` → `estimation_recovery`); the streaming benchmark at 4000 items / 1000 batches stays near 400 KiB traced peak and the existing 40-item benchmark keeps its `< 4096 KiB` bound. When sample archives are unavailable (for example a file-backed ledger reopened after a return), recovery falls back to an O(1) boundary-snapshot rollback and records `BASIS_BUDGET_FALLBACK`.

## 3. SQLite Persistence Schema

- `tanning_generations`: Stores generation snapshots (`generation_id`, `parent_generation_id`, `restored_from_generation_id`, `recipe_version`, `step_index`, `weights_json`, `scale_anchor_json`, `drift_snapshot_json`, `status`, `created_seq`, `notes`). Repair replays persist corrected lineages as additional `ACTIVE` generations with `withdrawal_repair_replay:*` notes.
- `drum_receipts`: Stores idempotent commit receipts (`batch_key`, `generation_id`, `payload_digest`, `sample_count`, `summary_json`, `status`, `committed_seq`). Duplicate `batch_key` with matching digest returns `replayed=True`; mismatched digest raises a conflict error. Receipt statuses are `COMMITTED`, `WITHDRAWN`, or `ROLLED_BACK`.
- `withdrawn_drums`: Records retracted batch keys (`withdrawal_id`, `batch_key`, `generation_id`, `reason`, `delta_json`, `withdrawn_seq`).
- `withdrawal_repairs`: Records the recovery decision and lifecycle (`repair_id`, `boundary_generation_id`, `restore_generation_id`, `fence_generation_id`, `withdrawal_ids_json`, `batch_keys_json`, `mode`, `status` (`PENDING`/`APPLIED`/`SUPERSEDED`), `decision_json` including the receipt basis, `created_seq`).

## 4. Operational Interfaces

### CLI Subcommands
- `python3 -m wetblue_tanning_batch demo [--db-path PATH]`
- `python3 -m wetblue_tanning_batch bench [--items N] [--batches B]`
- `python3 -m wetblue_tanning_batch fault-replay [--items N]`
- `python3 -m wetblue_tanning_batch serve [--host HOST] [--port PORT] [--db-path PATH]`

### HTTP Status Codes
- `200 OK`: Successful health check, route listing, checkpoint read, idempotent replay, rollback, withdrawal confirmation (with `pending_repair=true` and the `estimation_recovery` decision/basis), or parity run.
- `201 Created`: Newly committed drum batch receipt; the first commit after a confirmed return additionally carries a non-null `retraction_repair` block with the resume decision basis.
- `400 Bad Request`: Malformed JSON or invalid payload parameters.
- `404 Not Found`: Unknown route or unknown target generation / batch key.
- `409 Conflict`: Stale generation fence (including a commit citing the pre-repair generation after a return), recipe version mismatch, or batch-key payload conflict.

### Withdrawal Recovery Receipt Contract
- `POST /api/v1/drums/withdraw` returns the existing withdrawal audit fields plus `affected_boundary` / `boundary_version` (the commit generation containing the returned batch), `restore_generation_id` / `restored_version` (the preceding clean snapshot), `pending_repair=true`, `repair_job_id`, and `estimation_recovery` (a `wetblue.recovery/v1` decision with `state=PENDING_REPAIR`, `action`, Chinese/English `basis` lines and `basis_codes`, surviving batch/sample counts, anchor-provenance flag, and the budget envelope).
- The next successful `POST /api/v1/drums/commit` returns `retraction_repair` (and the identical `estimation_recovery`) with `state=ESTIMATION_RESUMED`, `action=targeted_survivor_lineage_replay` (or `boundary_snapshot_rollback` fallback), `fence_generation_id` / `new_profile_epoch`, consumed withdrawal ids/keys, replay metrics (`elapsed_ms`, `peak_memory_kib`, counts), and the written basis. Later commits carry `retraction_repair=null`.
- `GET /api/v1/drums/checkpoint` exposes `estimation_recovery.state` (`NORMAL` / `PENDING_REPAIR`), the pending boundary/keys/basis, all repair jobs, and the active policy budgets.

## 5. Planned Phase-2 Gaps (Non-Blocking)

- Authenticated multi-tenant operator RBAC on HTTP write endpoints.
- Background compaction of historical rolled-back generation JSON snapshots.
- Export adapters for external laboratory LIMS shrinkage-temperature certificates.

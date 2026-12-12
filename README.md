> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Wet-Blue Chrome Tanning Drum Batch Alignment (`wetblue_tanning_batch`)

A pure Python 3.11 standard-library numerical training and telemetry aggregation engine for wet-blue chrome tanning drums. It collects multi-drum bath telemetry (`bath_ph`, `cr2o3_offer_pct`, `float_ratio`, `drum_rpm`, `liquor_temp_c`) to update shrinkage-temperature (`shrink_temp_c`) regression weights across arbitrary micro-batch, single-item, shuffled, sharded, and masked-slot execution patterns without numerical drift or stale rollback contamination.

## Local Pure-Python Quickstart

No third-party packages or virtual environment installs are required. Run tests and CLI commands directly from the project root with Python 3.11+:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

If `pytest` is available in your local environment:

```bash
PYTHONPATH=src pytest -q
```

Run the interactive demonstration, memory/latency benchmark, and fault-replay verification via the CLI:

```bash
PYTHONPATH=src python3 -m wetblue_tanning_batch demo
PYTHONPATH=src python3 -m wetblue_tanning_batch bench --items 240 --batches 12
PYTHONPATH=src python3 -m wetblue_tanning_batch fault-replay --items 24
```

Start the local HTTP API server without containers:

```bash
PYTHONPATH=src python3 -m wetblue_tanning_batch serve --host 127.0.0.1 --port 8000
```

## Domain Architecture and Subpackages

The codebase is organized into seven physically isolated domain packages under `src/wetblue_tanning_batch/` connected as an acyclic pipeline:

1. `drum_hide_ingest`: Validates drum telemetry, enforces causal tanning-stage timestamp cutoffs, strips empty or padded mask slots, filters non-finite and sentinel sensor readings, and assigns canonical `(tannery_drum, hide_bundle, sample_seq)` shards.
2. `chrome_shrink_scale`: Fits and applies median-centered, shift-invariant channel standardization with zero-spread and empty-drum guards so large baseline offsets do not degrade precision.
3. `tannery_shard_sum`: Accumulates exact rational first- and second-order sufficient statistics across drums and shards, quantizing to 10-decimal `Decimal` strings on readout, and supports exact late-drum withdrawal deltas.
4. `liquor_grad_step`: Accumulates staged micro-batch gradients for shrinkage-temperature weights using L1/L2 regularized stepping, norm clipping, stage-decay learning rates, generation fencing, and rollback gradient wiping.
5. `scald_drift_gate`: Tracks cross-batch grain-scald drift, computes max-shifted normalized drum importance weights safe from exponential overflow/underflow, quarantines outlier drums, and enforces liquor-recipe version fencing.
6. `hide_ckpt_ledger`: Persists generations, idempotent drum receipts, and late withdrawals in SQLite WAL mode with `BEGIN IMMEDIATE` optimistic generation locking and atomic version rollback, plus a `withdrawal_repairs` audit table for the return-to-estimation resume decision.
7. `tanning_parity_kit`: Runs six-mode numerical parity checks (`single`, `micro`, `full`, `shuffled`, `sharded`, `padded`), rollback/withdrawal fault-replay suites, and `tracemalloc` linear-memory benchmarks.

A cross-cutting `estimation_recovery` policy module coordinates the wet-blue spot-check return workflow through the existing commit / withdraw / rollback entries: a confirmed `withdraw` applies the exact rational delta immediately and records a pending repair boundary with a written basis; estimation resumes at the next commit boundary via a budget-bounded targeted replay of surviving batches (equivalent to a pipeline that never ingested the returned batch); verbatim old-batch retries always replay the original receipt; and rollback composes with confirmed withdrawals. Every decision and its evidence are returned in the withdrawal/commit/rollback receipts and in `GET /api/v1/drums/checkpoint`.

## HTTP API and Configuration

Runtime defaults live in `config/defaults.json` (recipe version, shard count, sentinel bounds, elastic-net regularization settings, and scald drift gate thresholds).

Exposed HTTP endpoints (`ThreadingHTTPServer`):

- `GET /healthz`: Liveness and active generation summary.
- `GET /routes`: Machine-readable route directory.
- `POST /api/v1/drums/commit`: Commit an idempotent drum telemetry batch against an expected generation fence. The first commit after a confirmed return carries the `retraction_repair` resume note with its basis.
- `GET /api/v1/drums/checkpoint`: Inspect active weights, scale anchor, drift gate state, ledger receipts, and the estimation-recovery decision state.
- `POST /api/v1/drums/rollback`: Roll back to a historical generation and fence downstream components; confirmed withdrawals inside the restored version stay excluded via rollback composition.
- `POST /api/v1/drums/withdraw`: Confirm a late/spot-check drum return; subtracts exact moments and records the pending estimation-resume decision and receipt basis.
- `POST /api/v1/drums/parity`: Execute six-mode parity verification on demand.

## Phase-2 Extension Roadmap

Current scope targets single-tannery deterministic training and checkpoint governance. Planned Phase-2 hooks documented in `docs/DESIGN.md` include:

- Multi-plant asynchronous ledger replication with deterministic conflict resolution across tannery sites.
- Piecewise-linear hide-thickness interaction terms extending the five core bath telemetry channels.
- Streaming sensor broker adapters feeding `drum_hide_ingest` directly from PLC drum controllers.

## Optional Container Deployment

For isolated HTTP service deployment using the included `Dockerfile` and `docker-compose.yml` (port `18577` mapped to container port `8000`):

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18577/healthz
docker compose down
```

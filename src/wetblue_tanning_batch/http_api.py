"""Pure-stdlib ThreadingHTTPServer API and direct-dispatch router for chrome tanning."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from wetblue_tanning_batch.chrome_shrink_scale import ScalingFenceError
from wetblue_tanning_batch.drum_hide_ingest import IngestValidationError
from wetblue_tanning_batch.hide_ckpt_ledger import (
    BatchIdempotencyConflictError,
    LedgerError,
    LedgerNotFoundError,
    StaleGenerationError,
)
from wetblue_tanning_batch.liquor_grad_step import GenerationFenceError
from wetblue_tanning_batch.pipeline import WetBlueTanningPipeline
from wetblue_tanning_batch.scald_drift_gate import RecipeVersionFenceError
from wetblue_tanning_batch.tannery_shard_sum import ReducerError

ROUTE_DIRECTORY: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Service liveness and active generation"},
    {"method": "GET", "path": "/routes", "summary": "Machine-readable route catalog"},
    {"method": "POST", "path": "/api/v1/drums/commit", "summary": "Commit an idempotent drum telemetry batch"},
    {"method": "GET", "path": "/api/v1/drums/checkpoint", "summary": "Inspect active checkpoint and drift gate"},
    {"method": "POST", "path": "/api/v1/drums/rollback", "summary": "Roll back to a historical generation"},
    {"method": "POST", "path": "/api/v1/drums/parity", "summary": "Execute six-mode batch invariance parity check"},
    {"method": "POST", "path": "/api/v1/drums/withdraw", "summary": "Retract a late or contaminated drum batch"},
)

_CONFLICT_ERRORS = (
    StaleGenerationError, BatchIdempotencyConflictError,
    GenerationFenceError, ScalingFenceError, RecipeVersionFenceError,
)
_BAD_REQUEST_ERRORS = (IngestValidationError, ReducerError, LedgerError, ValueError, TypeError)


class TanningApiRouter:
    """Socket-free HTTP request dispatcher for unit testing and server delegation."""

    def __init__(self, pipeline: WetBlueTanningPipeline) -> None:
        self._pipeline = pipeline

    def dispatch(
        self, method: str, raw_path: str, payload: dict[str, Any] | None = None
    ) -> tuple[int, dict[str, Any]]:
        """Route a parsed HTTP request and return (status_code, json_body)."""
        path = urlparse(raw_path).path.rstrip("/") or "/"
        verb = method.upper()
        body = payload or {}
        try:
            if verb == "GET" and path == "/healthz":
                ckpt = self._pipeline.get_checkpoint()
                return (200, {"status": "ok", "service": "wetblue_tanning_batch", "generation_id": ckpt["generation_id"], "recipe_version": ckpt["recipe_version"]})
            if verb == "GET" and path == "/routes":
                return (200, {"routes": list(ROUTE_DIRECTORY)})
            if verb == "GET" and path == "/api/v1/drums/checkpoint":
                return (200, self._pipeline.get_checkpoint())
            if verb == "POST" and path == "/api/v1/drums/commit":
                return self._handle_commit(body)
            if verb == "POST" and path == "/api/v1/drums/rollback":
                if "target_generation_id" not in body:
                    return (400, {"error": "target_generation_id is required"})
                return (200, self._pipeline.rollback_generation(int(body["target_generation_id"]), str(body.get("reason", "http_rollback"))))
            if verb == "POST" and path == "/api/v1/drums/parity":
                items, seed = int(body.get("items", 24)), int(body.get("seed", 1508))
                if items <= 0 or items > 2000:
                    return (400, {"error": "items must be between 1 and 2000"})
                return (200, self._pipeline.run_parity(items=items, seed=seed))
            if verb == "POST" and path == "/api/v1/drums/withdraw":
                batch_key = str(body.get("batch_key", "")).strip()
                if not batch_key:
                    return (400, {"error": "batch_key is required"})
                return (200, self._pipeline.withdraw_batch(batch_key, str(body.get("reason", "http_withdrawal"))))
            return (404, {"error": f"Route not found: {verb} {path}"})
        except _CONFLICT_ERRORS as exc:
            return (409, {"error": str(exc), "error_type": type(exc).__name__})
        except LedgerNotFoundError as exc:
            return (404, {"error": str(exc), "error_type": type(exc).__name__})
        except _BAD_REQUEST_ERRORS as exc:
            return (400, {"error": str(exc), "error_type": type(exc).__name__})

    def _handle_commit(self, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        batch_key = str(body.get("batch_key", "")).strip()
        records = body.get("records")
        if not batch_key or not isinstance(records, list):
            return (400, {"error": "batch_key (str) and records (list) are required"})
        exp_gen = None if body.get("expected_generation_id") is None else int(body["expected_generation_id"])
        cutoff = None if body.get("cutoff_ts") is None else int(body["cutoff_ts"])
        recipe = None if body.get("recipe_version") is None else str(body["recipe_version"])
        result = self._pipeline.commit_batch(
            batch_key=batch_key, raw_records=records, expected_generation_id=exp_gen,
            cutoff_ts=cutoff, recipe_version=recipe, notes=str(body.get("notes", "http_commit")),
        )
        return (200 if result.get("replayed") else 201, result)


class _TanningHTTPHandler(BaseHTTPRequestHandler):
    """Thin ThreadingHTTPServer handler delegating to TanningApiRouter."""

    router: TanningApiRouter

    def do_GET(self) -> None:
        self._send_json(*self.router.dispatch("GET", self.path, None))

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            body = json.loads(raw.decode("utf-8")) if raw else {}
            if not isinstance(body, dict):
                self._send_json(400, {"error": "JSON body must be an object"})
                return
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_json(400, {"error": f"Malformed JSON payload: {exc}"})
            return
        self._send_json(*self.router.dispatch("POST", self.path, body))

    def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format: str, *args: Any) -> None:
        return None


def create_http_server(host: str, port: int, pipeline: WetBlueTanningPipeline) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer bound to host:port."""
    handler_cls = type("BoundTanningHTTPHandler", (_TanningHTTPHandler,), {"router": TanningApiRouter(pipeline)})
    server = ThreadingHTTPServer((host, port), handler_cls)
    server.daemon_threads = True
    return server


def serve_http(host: str = "127.0.0.1", port: int = 8000, db_path: str = ":memory:") -> None:
    """Start blocking ThreadingHTTPServer until interrupted."""
    with WetBlueTanningPipeline(db_path=db_path) as pipeline:
        server = create_http_server(host, port, pipeline)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()

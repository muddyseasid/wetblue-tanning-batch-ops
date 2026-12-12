"""Command-line interface for demo, benchmark, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Sequence

from wetblue_tanning_batch.http_api import serve_http
from wetblue_tanning_batch.pipeline import WetBlueTanningPipeline, load_default_config


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level CLI parser for wetblue_tanning_batch."""
    defaults = load_default_config()
    http_defaults = defaults.get("http", {})
    default_host = str(http_defaults.get("host", "127.0.0.1"))
    default_port = int(http_defaults.get("port", 8000))

    parser = argparse.ArgumentParser(
        prog="wetblue_tanning_batch",
        description=(
            "Chrome tanning drum shrinkage-temperature micro-batch alignment, "
            "elastic-net accumulation, and rollback isolation CLI."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo_parser = subparsers.add_parser(
        "demo",
        help="Run a full commit, idempotent replay, rollback, and six-mode parity demonstration.",
    )
    demo_parser.add_argument(
        "--db-path",
        default=":memory:",
        help="SQLite ledger file path (defaults to in-memory database).",
    )
    demo_parser.add_argument(
        "--compact",
        action="store_true",
        help="Emit compact single-line JSON output.",
    )

    bench_parser = subparsers.add_parser(
        "bench",
        help="Run streaming throughput, P95 latency, and tracemalloc memory benchmark.",
    )
    bench_parser.add_argument(
        "--items",
        type=int,
        default=240,
        help="Total tanning telemetry samples to stream.",
    )
    bench_parser.add_argument(
        "--batches",
        type=int,
        default=12,
        help="Number of micro-batches to partition items across.",
    )
    bench_parser.add_argument(
        "--seed",
        type=int,
        default=1508,
        help="Deterministic dataset random seed.",
    )
    bench_parser.add_argument(
        "--compact",
        action="store_true",
        help="Emit compact single-line JSON output.",
    )

    fault_parser = subparsers.add_parser(
        "fault-replay",
        help="Execute six-mode parity, shift invariance, withdrawal, and rollback fencing audit.",
    )
    fault_parser.add_argument(
        "--items",
        type=int,
        default=24,
        help="Sample count for parity and fault-replay verification.",
    )
    fault_parser.add_argument(
        "--seed",
        type=int,
        default=1508,
        help="Deterministic random seed for synthetic drum streams.",
    )
    fault_parser.add_argument(
        "--compact",
        action="store_true",
        help="Emit compact single-line JSON output.",
    )

    serve_parser = subparsers.add_parser(
        "serve",
        help="Start the stdlib ThreadingHTTPServer API.",
    )
    serve_parser.add_argument(
        "--host",
        default=default_host,
        help=f"Bind address (default: {default_host}).",
    )
    serve_parser.add_argument(
        "--port",
        type=int,
        default=default_port,
        help=f"TCP listen port (default: {default_port}).",
    )
    serve_parser.add_argument(
        "--db-path",
        default=":memory:",
        help="SQLite ledger file path for durable checkpoint storage.",
    )

    return parser


def _emit_json(payload: dict[str, Any], compact: bool = False) -> None:
    if compact:
        text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    else:
        text = json.dumps(payload, indent=2, sort_keys=True)
    sys.stdout.write(text + "\n")


def dispatch_cli(argv: Sequence[str] | None = None) -> tuple[int, dict[str, Any] | None]:
    """Parse arguments, execute the selected command, and return (exit_code, result)."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        with WetBlueTanningPipeline(db_path=args.db_path) as pipeline:
            result = pipeline.run_demo()
        _emit_json(result, compact=args.compact)
        return (0, result)

    if args.command == "bench":
        with WetBlueTanningPipeline(db_path=":memory:") as pipeline:
            result = pipeline.run_benchmark(
                items=args.items,
                batches=args.batches,
                seed=args.seed,
            )
        _emit_json(result, compact=args.compact)
        return (0, result)

    if args.command == "fault-replay":
        with WetBlueTanningPipeline(db_path=":memory:") as pipeline:
            result = pipeline.run_fault_replay(items=args.items, seed=args.seed)
        _emit_json(result, compact=args.compact)
        exit_code = 0 if result.get("all_checks_passed") else 1
        return (exit_code, result)

    if args.command == "serve":
        serve_http(host=args.host, port=args.port, db_path=args.db_path)
        return (0, None)

    return (2, {"error": f"Unknown command: {args.command}"})


def main(argv: Sequence[str] | None = None) -> int:
    """Entrypoint returning an OS exit code."""
    code, _ = dispatch_cli(argv)
    return code

"""Unit tests for pipeline orchestration, HTTP router/server, and CLI commands."""

from __future__ import annotations

import contextlib
import io
import json
import threading
import unittest
import urllib.request

from wetblue_tanning_batch.cli import dispatch_cli
from wetblue_tanning_batch.http_api import TanningApiRouter, create_http_server
from wetblue_tanning_batch.pipeline import WetBlueTanningPipeline
from wetblue_tanning_batch.tanning_parity_kit import generate_tanning_dataset


def _raw_dicts(count: int = 8, seed: int = 1508) -> list[dict]:
    items = generate_tanning_dataset(count=count, seed=seed, cutoff_ts=1000)
    return [
        {
            "tannery_drum": r.tannery_drum,
            "hide_bundle": r.hide_bundle,
            "sample_seq": r.sample_seq,
            "stage_ts": r.stage_ts,
            "bath_ph": r.bath_ph,
            "cr2o3_offer_pct": r.cr2o3_offer_pct,
            "float_ratio": r.float_ratio,
            "drum_rpm": r.drum_rpm,
            "liquor_temp_c": r.liquor_temp_c,
            "shrink_temp_c": r.shrink_temp_c,
        }
        for r in items
    ]


class TestApiAndCli(unittest.TestCase):
    """Tests direct HTTP router dispatch, ephemeral HTTP smoke test, and CLI modes."""

    def test_router_healthz_routes_and_checkpoint(self) -> None:
        with WetBlueTanningPipeline(":memory:") as pipeline:
            router = TanningApiRouter(pipeline)
            code, health = router.dispatch("GET", "/healthz")
            self.assertEqual(code, 200)
            self.assertEqual(health["status"], "ok")
            self.assertEqual(health["generation_id"], 1)

            code, routes = router.dispatch("GET", "/routes")
            self.assertEqual(code, 200)
            paths = {item["path"] for item in routes["routes"]}
            self.assertIn("/api/v1/drums/commit", paths)
            self.assertIn("/api/v1/drums/rollback", paths)

            code, ckpt = router.dispatch("GET", "/api/v1/drums/checkpoint")
            self.assertEqual(code, 200)
            self.assertEqual(ckpt["generation_id"], 1)

    def test_router_commit_replay_conflict_and_rollback_cycle(self) -> None:
        records = _raw_dicts(12)
        with WetBlueTanningPipeline(":memory:") as pipeline:
            router = TanningApiRouter(pipeline)
            code, c1 = router.dispatch(
                "POST",
                "/api/v1/drums/commit",
                {"batch_key": "api-b1", "expected_generation_id": 1, "records": records[:6]},
            )
            self.assertEqual(code, 201)
            self.assertEqual(c1["generation_id"], 2)

            code, replay = router.dispatch(
                "POST",
                "/api/v1/drums/commit",
                {"batch_key": "api-b1", "expected_generation_id": 1, "records": records[:6]},
            )
            self.assertEqual(code, 200)
            self.assertTrue(replay["replayed"])

            code, conflict = router.dispatch(
                "POST",
                "/api/v1/drums/commit",
                {"batch_key": "api-b1", "expected_generation_id": 2, "records": records[6:]},
            )
            self.assertEqual(code, 409)
            self.assertEqual(conflict["error_type"], "BatchIdempotencyConflictError")

            code, c2 = router.dispatch(
                "POST",
                "/api/v1/drums/commit",
                {"batch_key": "api-b2", "expected_generation_id": 2, "records": records[6:]},
            )
            self.assertEqual(code, 201)
            self.assertEqual(c2["generation_id"], 3)

            code, rb = router.dispatch(
                "POST",
                "/api/v1/drums/rollback",
                {"target_generation_id": 2, "reason": "api_test_rollback"},
            )
            self.assertEqual(code, 200)
            self.assertEqual(rb["new_generation_id"], 4)
            self.assertEqual(rb["restored_from_generation_id"], 2)

            code, stale = router.dispatch(
                "POST",
                "/api/v1/drums/commit",
                {"batch_key": "api-b3", "expected_generation_id": 3, "records": records[:4]},
            )
            self.assertEqual(code, 409)
            self.assertEqual(stale["error_type"], "StaleGenerationError")

    def test_router_parity_withdraw_and_error_routes(self) -> None:
        records = _raw_dicts(6)
        with WetBlueTanningPipeline(":memory:") as pipeline:
            router = TanningApiRouter(pipeline)
            code, parity = router.dispatch("POST", "/api/v1/drums/parity", {"items": 12, "seed": 1508})
            self.assertEqual(code, 200)
            self.assertTrue(parity["all_modes_match"])

            router.dispatch(
                "POST",
                "/api/v1/drums/commit",
                {"batch_key": "api-wd", "expected_generation_id": 1, "records": records},
            )
            code, wd = router.dispatch(
                "POST",
                "/api/v1/drums/withdraw",
                {"batch_key": "api-wd", "reason": "late_lab_fail"},
            )
            self.assertEqual(code, 200)
            self.assertEqual(wd["batch_key"], "api-wd")

            code, missing = router.dispatch("GET", "/api/v1/unknown")
            self.assertEqual(code, 404)
            self.assertIn("error", missing)

    def test_ephemeral_port_http_smoke(self) -> None:
        with WetBlueTanningPipeline(":memory:") as pipeline:
            server = create_http_server("127.0.0.1", 0, pipeline)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                    self.assertEqual(resp.status, 200)
                    data = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(data["status"], "ok")
                    self.assertEqual(data["generation_id"], 1)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_cli_demo_command(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code, payload = dispatch_cli(["demo", "--compact"])
        self.assertEqual(code, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["idempotent_replay"]["replayed"])
        self.assertTrue(parsed["six_mode_parity"]["all_modes_match"])
        self.assertEqual(payload["rollback"]["restored_from"], 2)

    def test_cli_bench_command(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code, _ = dispatch_cli(["bench", "--items", "24", "--batches", "4", "--compact"])
        self.assertEqual(code, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["items"], 24)
        self.assertEqual(parsed["batches"], 4)
        self.assertGreater(parsed["peak_memory_kib"], 0.0)

    def test_cli_fault_replay_command(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code, _ = dispatch_cli(["fault-replay", "--items", "12", "--compact"])
        self.assertEqual(code, 0)
        parsed = json.loads(buf.getvalue())
        self.assertTrue(parsed["all_checks_passed"])
        self.assertTrue(parsed["rollback_wiped_staged_gradients"])


if __name__ == "__main__":
    unittest.main()

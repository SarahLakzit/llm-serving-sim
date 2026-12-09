#!/usr/bin/env python3
"""Golden tests for the serving simulator.

Every timeline below was computed by hand from the documented cost model
(prefill 0.05 ms/token; decode step = 8 + 0.5*batch ms). The tests exist
so the simulator can be trusted as the "answer key" for the experiments.

Run:  python3 verification/test_p9.py
"""

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sim"))

import engine
from engine import Request, SimConfig, CostModel, PagedKVCache, simulate


def req(rid, arrival, prompt, output, prefix=0):
    return Request(rid=rid, arrival_ms=arrival, prompt_tokens=prompt,
                   output_tokens=output, prefix_tokens=prefix)


class CostModelTests(unittest.TestCase):
    def test_prefill(self):
        self.assertEqual(CostModel().prefill_ms(100), 5.0)

    def test_decode_step(self):
        self.assertEqual(CostModel().decode_step_ms(1), 8.5)
        self.assertEqual(CostModel().decode_step_ms(16), 16.0)


class PagedKVTests(unittest.TestCase):
    def test_pages_round_up(self):
        kv = PagedKVCache(total_pages=4, page_tokens=16)
        self.assertEqual(kv.pages_for(16), 1)
        self.assertEqual(kv.pages_for(17), 2)

    def test_reserve_release(self):
        kv = PagedKVCache(total_pages=4, page_tokens=16)
        self.assertTrue(kv.can_reserve(64))
        kv.reserve(32)
        self.assertFalse(kv.can_reserve(48))
        kv.release(32)
        self.assertEqual(kv.used_pages, 0)


class GoldenTimelineTests(unittest.TestCase):
    """Hand-computed schedules for each policy."""

    def test_fcfs_one_at_a_time(self):
        # R0: prompt 100 (prefill 5 ms), 3 tokens -> decode 3 x 8.5
        # finishes at 5 + 25.5 = 30.5 ms. R1 waits, then runs alone.
        wl = [req(0, 0, 100, 3), req(1, 1000, 100, 2)]
        res = simulate(wl, SimConfig(policy="fcfs"))
        r0, r1 = res.requests
        self.assertEqual(r0.first_token_ms, 5.0)
        self.assertEqual(r0.finish_ms, 30.5)
        self.assertEqual(r1.first_token_ms, 1005.0)
        self.assertEqual(r1.finish_ms, 1005.0 + 2 * 8.5)

    def test_static_batch_waits_and_finishes_together(self):
        # batch=2, timeout 50: R0 (t=0) waits for R1 (t=10); prefills are
        # sequential (t=15, t=20); two decode steps at 9 ms (batch of 2);
        # both finish together at 38 ms.
        wl = [req(0, 0, 100, 2), req(1, 10, 100, 2)]
        res = simulate(wl, SimConfig(policy="static", static_batch=2))
        r0, r1 = res.requests
        self.assertEqual(r0.first_token_ms, 15.0)
        self.assertEqual(r1.first_token_ms, 20.0)
        self.assertEqual(r0.finish_ms, 38.0)
        self.assertEqual(r1.finish_ms, 38.0)

    def test_static_timeout_partial_batch(self):
        # only one request ever arrives: it is admitted after the 50 ms
        # batch-fill timeout instead of waiting forever.
        wl = [req(0, 0, 100, 1)]
        res = simulate(wl, SimConfig(policy="static", static_batch=8))
        r0 = res.requests[0]
        self.assertEqual(r0.admitted_ms, 50.0)
        self.assertEqual(r0.first_token_ms, 55.0)

    def test_continuous_admits_mid_flight(self):
        # R1 arrives while R0 is decoding and joins immediately.
        # t=0 admit R0, prefill -> 5; decode B=1 -> 13.5 (gen 1)
        # R1 (arrival 10) admitted at 13.5, prefill -> 18.5;
        # decode B=2 (9 ms) -> 27.5: R0 finishes; decode B=1 -> 36: R1 done.
        wl = [req(0, 0, 100, 2), req(1, 10, 100, 2)]
        res = simulate(wl, SimConfig(policy="continuous"))
        r0, r1 = res.requests
        self.assertEqual(r0.first_token_ms, 5.0)
        self.assertEqual(r0.finish_ms, 27.5)
        self.assertEqual(r1.first_token_ms, 18.5)
        self.assertEqual(r1.finish_ms, 36.0)

    def test_prefix_cache_skips_shared_prompt(self):
        # Both requests share a 100-token system prompt + 100 own tokens.
        # R0 pays full prefill (200 * 0.05 = 10 ms); R1 hits the cache and
        # pays only its own 100 tokens (5 ms).
        wl = [req(0, 0, 100, 2, prefix=100), req(1, 10, 100, 2, prefix=100)]
        res = simulate(wl, SimConfig(policy="continuous_prefix"))
        r0, r1 = res.requests
        self.assertEqual(r0.first_token_ms, 10.0)      # full 200-token prefill
        self.assertFalse(r0.prefix_hit)
        self.assertTrue(r1.prefix_hit)
        # R1 admitted after R0's first decode step (t=18.5), prefill 5 ms
        self.assertEqual(r1.first_token_ms, 23.5)

    def test_no_prefix_cache_without_policy(self):
        wl = [req(0, 0, 100, 2, prefix=100), req(1, 10, 100, 2, prefix=100)]
        res = simulate(wl, SimConfig(policy="continuous"))
        r1 = res.requests[1]
        self.assertFalse(r1.prefix_hit)
        self.assertEqual(r1.first_token_ms, 28.5)      # 18.5 + 10 ms prefill

    def test_kv_full_blocks_admission(self):
        # 4 pages of 16 tokens = 64 tokens total. Each request needs
        # ceil((32+20)/16) = 4 pages -> only one fits at a time.
        wl = [req(0, 0, 32, 20), req(1, 5, 32, 20)]
        cfg = SimConfig(policy="continuous", kv_pages=4, page_tokens=16)
        res = simulate(wl, cfg)
        r0, r1 = res.requests
        self.assertEqual(r1.admitted_ms, r0.finish_ms)  # had to wait for KV

    def test_oversized_request_rejected(self):
        wl = [req(0, 0, 1000, 10)]
        cfg = SimConfig(policy="continuous", kv_pages=4)
        with self.assertRaises(ValueError):
            simulate(wl, cfg)


class DeterminismTests(unittest.TestCase):
    def test_same_seed_same_result(self):
        a = engine.make_workload(50, 10_000, seed=7)
        b = engine.make_workload(50, 10_000, seed=7)
        ra = engine.summarize(simulate(a, SimConfig(policy="continuous")))
        rb = engine.summarize(simulate(b, SimConfig(policy="continuous")))
        self.assertEqual(ra, rb)

    def test_summary_keys(self):
        wl = [req(0, 0, 50, 5)]
        s = engine.summarize(simulate(wl, SimConfig(policy="fcfs")))
        for key in ("ttft_p50_ms", "throughput_req_per_s", "e2e_p95_ms",
                    "kv_util_mean", "completed"):
            self.assertIn(key, s)
        self.assertEqual(s["completed"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)

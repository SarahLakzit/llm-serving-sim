#!/usr/bin/env python3
"""Run the serving-policy comparison experiments and write results/.

Experiment 1 (the headline): latency and throughput vs offered load for
four scheduling policies — fcfs, static batching, continuous batching,
continuous batching + prefix caching.

Experiment 2: KV-cache pressure — same continuous policy with a small
and a large KV cache, showing when memory (not compute) becomes the
bottleneck and requests start queueing.

Everything is deterministic (fixed seeds) and reproducible with:
    python3 experiments/run_experiments.py
"""

import csv
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sim"))

import charts
import engine

RESULTS = os.path.join(ROOT, "results")
SIM_MS = 60_000.0            # 60 simulated seconds per data point
SEED = 20261209

POLICY_LABELS = {
    "fcfs": "FCFS (no batching)",
    "static": "static batching (B=8)",
    "continuous": "continuous batching",
    "continuous_prefix": "continuous + prefix cache",
}


def run_point(policy, req_per_s, kv_pages=2048):
    n = int(req_per_s * SIM_MS / 1000)
    workload = engine.make_workload(n, SIM_MS, seed=SEED + int(req_per_s * 10))
    cfg = engine.SimConfig(policy=policy, kv_pages=kv_pages)
    return engine.summarize(engine.simulate(workload, cfg))


def main():
    os.makedirs(RESULTS, exist_ok=True)
    rates = [0.5, 1, 2, 4, 8, 16, 32]

    # ---- experiment 1: policy comparison under rising load ----
    rows = []
    for policy in engine.POLICIES:
        for rate in rates:
            s = run_point(policy, rate)
            s["offered_req_per_s"] = rate
            rows.append(s)
            print(f"{policy:20s} load={rate:5.1f} req/s  "
                  f"ttft_p50={s['ttft_p50_ms']:9.1f} ms  "
                  f"ttft_p95={s['ttft_p95_ms']:9.1f} ms  "
                  f"thr={s['throughput_req_per_s']:6.2f} req/s")

    csv_path = os.path.join(RESULTS, "policy_sweep.csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    def series_for(metric):
        return [
            (POLICY_LABELS[p], None,
             [(r["offered_req_per_s"], r[metric]) for r in rows
              if r["policy"] == p])
            for p in engine.POLICIES
        ]

    charts.line_chart(
        os.path.join(RESULTS, "ttft_vs_load.svg"),
        "Time to first token vs offered load (simulated)",
        "offered load (requests/s)", "TTFT p95 (model-ms, log scale)",
        series_for("ttft_p95_ms"), log_y=True)
    charts.line_chart(
        os.path.join(RESULTS, "throughput_vs_load.svg"),
        "Sustained throughput vs offered load (simulated)",
        "offered load (requests/s)", "completed requests/s",
        series_for("throughput_req_per_s"))
    charts.line_chart(
        os.path.join(RESULTS, "tpot_vs_load.svg"),
        "Time per output token vs offered load (simulated)",
        "offered load (requests/s)", "TPOT p50 (model-ms, log scale)",
        series_for("tpot_p50_ms"), log_y=True)

    # ---- experiment 2: KV-cache pressure (continuous batching) ----
    kv_rows = []
    for kv_pages, label in [(256, "small KV cache (4k tokens)"),
                            (2048, "large KV cache (32k tokens)")]:
        for rate in rates:
            s = run_point("continuous", rate, kv_pages=kv_pages)
            kv_rows.append((label, rate, s))

    kv_csv = os.path.join(RESULTS, "kv_pressure.csv")
    with open(kv_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["config", "offered_req_per_s", "ttft_p95_ms",
                    "throughput_req_per_s", "kv_util_mean"])
        for label, rate, s in kv_rows:
            w.writerow([label, rate, round(s["ttft_p95_ms"], 2),
                        round(s["throughput_req_per_s"], 3),
                        round(s["kv_util_mean"], 3)])

    by_label = {}
    for label, rate, s in kv_rows:
        by_label.setdefault(label, []).append((rate, s["ttft_p95_ms"]))
    charts.line_chart(
        os.path.join(RESULTS, "kv_pressure.svg"),
        "KV-cache size decides when memory becomes the bottleneck (simulated)",
        "offered load (requests/s)", "TTFT p95 (model-ms)",
        [(label, None, pts) for label, pts in by_label.items()])

    print(f"\nwrote {csv_path}")
    print(f"wrote {kv_csv}")
    print("wrote 4 SVG charts to results/")


if __name__ == "__main__":
    main()

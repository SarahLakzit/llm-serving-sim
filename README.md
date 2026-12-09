# LLM Serving Simulator — why batching makes LLMs cheap to serve

**Project 9 of 9 in my AI-chip portfolio.**

A small, fully deterministic simulator of the scheduling heart of an LLM
serving system — the same ideas that power **vLLM**, **TensorRT-LLM**, and
every commercial inference API. It answers the question every serving
engineer starts with: *which scheduling policy keeps latency low as traffic
grows, and what breaks first — compute or KV-cache memory?*

Pure Python standard library. No dependencies, no GPU, no model weights.
**14/14 golden unit tests pass** — every policy's timeline is checked
against hand-computed schedules.

## The four policies, one picture

![TTFT vs load](results/ttft_vs_load.svg)

Same 60 simulated seconds, same request stream, rising offered load:

| Policy | Idea | Result in simulation |
|--------|------|----------------------|
| **FCFS** (no batching) | serve one request to the end, then the next | collapses at ~1.3 req/s; queue explodes |
| **Static batching** | collect 8, run them together to the end | ~5 req/s, but finished-early requests waste slots and everyone waits for the slowest |
| **Continuous batching** | a request joins the moment a slot frees, leaves the moment it's done | ~14 req/s with flat latency — this is vLLM's core idea |
| **Continuous + prefix cache** | shared system prompt is prefilled once, not per request | lowest time-to-first-token at every load |

![Throughput](results/throughput_vs_load.svg)
![TPOT](results/tpot_vs_load.svg)

## KV-cache memory is the second wall

The KV cache (attention state for every token) lives in limited "GPU
memory", allocated in fixed pages like vLLM's PagedAttention. Shrink it
and the simulator shows exactly when memory — not compute — starts
queueing requests:

![KV pressure](results/kv_pressure.svg)

## What is modeled (and what is not)

Modeled, with an explicit cost model in `sim/engine.py`:

- Poisson request arrivals, uniform prompt/output lengths, a shared
  system-prompt prefix
- Prefill (compute-bound, per token) vs decode (bandwidth-bound: one step
  reads the weights once no matter how large the batch is — *this asymmetry
  is why batching works*)
- Paged KV cache with admission control; requests that don't fit wait
- Metrics: TTFT, TPOT, end-to-end latency, throughput, KV utilization

**Honest limitations** (see `docs/model.md`):

- All numbers are *simulated model-time* from a tunable cost model —
  **not measured on any real GPU or model**. The value is in the
  scheduling comparisons, which are deterministic and unit-tested.
- Admission control uses the request's true output length (an oracle) so
  no preemption is ever needed — real systems speculate or preempt.
- No preemption, no priority classes, no chunked prefill, no multi-GPU.

## Reproduce

Python 3.10+, nothing to install.

```bash
make test     # 14 golden unit tests (hand-computed timelines)
make run      # rerun both experiments, regenerate CSVs + SVG charts
```

## Repository layout

```
sim/engine.py            cost model, workload generator, paged KV cache,
                         scheduler (all four policies), metrics
sim/charts.py            hand-written SVG charts (no dependencies)
experiments/             the two experiments behind the charts above
verification/test_p9.py  golden tests: hand-computed schedule for every policy
docs/model.md            the cost model and every simplification, stated plainly
results/                 CSVs + SVG charts from the latest run
```

## Why this project exists

Projects 1–8 of this portfolio go down the stack: a matrix accelerator in
RTL, a CPU, and a SoC that combines them. This project goes up the stack:
given such hardware, how do you *serve* an LLM on it efficiently? The
dominant problems at that layer are scheduling and memory — and they can
be studied honestly with a small, verifiable simulator.

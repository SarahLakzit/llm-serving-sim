"""LLM inference serving simulator (pure Python, no dependencies).

Simulates the scheduling heart of an LLM serving system — the part that
tools like vLLM and TensorRT-LLM optimize:

  - requests arrive over time (Poisson process)
  - each request needs a PREFILL (process the prompt, produce token 1)
    followed by OUTPUT_LEN decode steps (one token each)
  - decode steps are memory-bandwidth bound, so one step can advance a
    whole BATCH of requests at little extra cost — this is why batching
    is the central idea of LLM serving
  - the KV cache (attention state) lives in limited "GPU memory",
    allocated in fixed-size PAGES, like vLLM's PagedAttention

Everything here is a SIMULATION with an explicit, tunable cost model.
Numbers are illustrative model-time (ms), not measurements of any real
GPU or model. The value is in the scheduling comparisons, which are
deterministic and unit-tested against hand-computed answers.
"""

from dataclasses import dataclass, field
import math
import random

# ---------------------------------------------------------------- cost model

@dataclass
class CostModel:
    """Illustrative cost model (NOT measured hardware numbers).

    prefill_ms_per_token : compute-bound prompt processing, per token
    decode_base_ms       : one decode step reads all model weights once,
                           no matter how many sequences are in the batch
    decode_ms_per_seq    : extra cost per batched sequence (KV cache reads)
    """
    prefill_ms_per_token: float = 0.05
    decode_base_ms: float = 8.0
    decode_ms_per_seq: float = 0.5

    def prefill_ms(self, tokens: int) -> float:
        return tokens * self.prefill_ms_per_token

    def decode_step_ms(self, batch_size: int) -> float:
        return self.decode_base_ms + self.decode_ms_per_seq * batch_size


# ------------------------------------------------------------------ requests

@dataclass
class Request:
    rid: int
    arrival_ms: float
    prompt_tokens: int            # excluding shared system prefix
    output_tokens: int            # oracle length (see docs/limitations)
    prefix_tokens: int = 0        # shared system-prompt prefix length

    # filled in by the simulator
    admitted_ms: float = None
    first_token_ms: float = None  # TTFT = first_token_ms - arrival_ms
    finish_ms: float = None
    generated: int = 0
    prefix_hit: bool = False      # prefill skipped thanks to prefix cache

    @property
    def total_prompt(self) -> int:
        return self.prefix_tokens + self.prompt_tokens


def make_workload(n_requests, duration_ms, seed, prompt_lo=50, prompt_hi=300,
                  out_lo=30, out_hi=150, prefix_tokens=100):
    """Deterministic workload: Poisson arrivals, uniform lengths."""
    rng = random.Random(seed)
    reqs = []
    t = 0.0
    rate = n_requests / duration_ms          # mean arrivals per ms
    for rid in range(n_requests):
        t += rng.expovariate(rate)
        reqs.append(Request(
            rid=rid,
            arrival_ms=t,
            prompt_tokens=rng.randint(prompt_lo, prompt_hi),
            output_tokens=rng.randint(out_lo, out_hi),
            prefix_tokens=prefix_tokens,
        ))
    return reqs


# ------------------------------------------------------------------ KV cache

class PagedKVCache:
    """Fixed pool of pages; each page holds `page_tokens` of KV state."""

    def __init__(self, total_pages, page_tokens=16):
        self.total_pages = total_pages
        self.page_tokens = page_tokens
        self.used_pages = 0

    def pages_for(self, tokens):
        return math.ceil(tokens / self.page_tokens)

    def can_reserve(self, tokens):
        return self.used_pages + self.pages_for(tokens) <= self.total_pages

    def reserve(self, tokens):
        assert self.can_reserve(tokens)
        self.used_pages += self.pages_for(tokens)

    def release(self, tokens):
        self.used_pages -= self.pages_for(tokens)
        assert self.used_pages >= 0

    @property
    def utilization(self):
        return self.used_pages / self.total_pages


# ----------------------------------------------------------------- simulator

POLICIES = ("fcfs", "static", "continuous", "continuous_prefix")


@dataclass
class SimConfig:
    policy: str = "continuous"
    static_batch: int = 8
    batch_timeout_ms: float = 50.0     # static: max wait to fill a batch
    max_batch: int = 64
    kv_pages: int = 2048               # 2048 * 16 = 32768 tokens of KV state
    page_tokens: int = 16
    prefix_caching: bool = False       # enabled by the continuous_prefix policy
    cost: CostModel = field(default_factory=CostModel)


@dataclass
class SimResult:
    requests: list                     # completed Request objects
    makespan_ms: float
    kv_util_trace: list                # (time_ms, utilization) samples
    policy: str


def _may_admit(cfg, running, waiting, t):
    """How many waiting requests may join the batch this iteration?"""
    if cfg.policy == "fcfs":
        if running:
            return 0
        return min(1, len(waiting))
    if cfg.policy == "static":
        if running:                    # static batches run to completion
            return 0
        # wait until the batch is full OR the oldest request has waited
        # longer than the timeout (the latency/throughput tradeoff knob)
        if len(waiting) >= cfg.static_batch:
            return cfg.static_batch
        # epsilon: t may have been set to exactly arrival+timeout, and float
        # subtraction can land just below the threshold -> livelock
        if waiting and t - waiting[0].arrival_ms >= cfg.batch_timeout_ms - 1e-9:
            return len(waiting)
        return 0
    # continuous policies: admit whenever there is a free slot
    return min(cfg.max_batch - len(running), len(waiting))


def simulate(workload, cfg: SimConfig) -> SimResult:
    """Iteration-level simulation. Deterministic for a given workload."""
    assert cfg.policy in POLICIES
    prefix_caching = cfg.policy == "continuous_prefix" or cfg.prefix_caching

    kv = PagedKVCache(cfg.kv_pages, cfg.page_tokens)
    cost = cfg.cost

    for req in workload:
        if kv.pages_for(req.total_prompt + req.output_tokens) > kv.total_pages:
            raise ValueError(
                f"request {req.rid} needs more KV pages than the whole cache")

    waiting = sorted(workload, key=lambda r: r.arrival_ms)
    arrived = []                       # arrived but not yet admitted
    running = []
    done = []
    kv_trace = []
    t = 0.0
    prefix_cache_valid = False         # system prompt already in cache?

    guard = 0
    while waiting or arrived or running:
        guard += 1
        if guard > 10_000_000:
            raise RuntimeError("simulation did not converge")

        # 1. move arrivals into the queue
        while waiting and waiting[0].arrival_ms <= t:
            arrived.append(waiting.pop(0))

        # 2. admissions (oracle admission control: reserve worst-case pages
        #    so a running request never needs preemption — see docs)
        n_admit = _may_admit(cfg, running, arrived, t)
        admitted = []
        for req in arrived[:n_admit] if n_admit else []:
            if kv.can_reserve(req.total_prompt + req.output_tokens):
                kv.reserve(req.total_prompt + req.output_tokens)
                req.admitted_ms = t
                admitted.append(req)
                running.append(req)
            else:
                break                  # KV full: try again next iteration
        for req in admitted:
            arrived.remove(req)

        # 3. prefills for newly admitted requests (sequential on the GPU)
        for req in admitted:
            if prefix_caching and req.prefix_tokens and prefix_cache_valid:
                prefill_tokens = req.prompt_tokens      # prefix is cached
                req.prefix_hit = True
            else:
                prefill_tokens = req.total_prompt
                if prefix_caching and req.prefix_tokens:
                    prefix_cache_valid = True
            t += cost.prefill_ms(prefill_tokens)
            req.first_token_ms = t

        # 4. one decode step advancing every running request
        if running:
            t += cost.decode_step_ms(len(running))
            still = []
            for req in running:
                req.generated += 1
                if req.generated >= req.output_tokens:
                    req.finish_ms = t
                    kv.release(req.total_prompt + req.output_tokens)
                    done.append(req)
                else:
                    still.append(req)
            running = still

        # 5. if nothing ran this iteration, jump time to the next event:
        #    the next arrival, or a static batch's fill timeout expiring
        if not running and not admitted:
            if not waiting and not arrived:
                break                        # all work complete
            if arrived and cfg.policy != "static":
                continue                     # retry admission (KV just freed)
            candidates = []
            if waiting:
                candidates.append(waiting[0].arrival_ms)
            if arrived and cfg.policy == "static":
                candidates.append(arrived[0].arrival_ms + cfg.batch_timeout_ms)
            if not candidates:
                raise RuntimeError("deadlock: queued work cannot be admitted")
            # never move time backward: arrivals that came in while a batch
            # was running are in the past and become eligible next iteration
            t = max(t, min(candidates))

        kv_trace.append((t, kv.utilization))

    return SimResult(requests=done, makespan_ms=t,
                     kv_util_trace=kv_trace, policy=cfg.policy)


# ------------------------------------------------------------------- metrics

def summarize(result: SimResult) -> dict:
    reqs = result.requests
    ttfts = sorted(r.first_token_ms - r.arrival_ms for r in reqs)
    e2es = sorted(r.finish_ms - r.arrival_ms for r in reqs)
    tpots = sorted(
        (r.finish_ms - r.first_token_ms) / max(1, r.output_tokens - 1)
        for r in reqs)

    def pct(values, p):
        if not values:
            return 0.0
        idx = min(len(values) - 1, int(math.ceil(p / 100 * len(values))) - 1)
        return values[idx]

    total_out = sum(r.output_tokens for r in reqs)
    return {
        "policy": result.policy,
        "completed": len(reqs),
        "makespan_ms": result.makespan_ms,
        "throughput_req_per_s": len(reqs) / (result.makespan_ms / 1000),
        "throughput_tok_per_s": total_out / (result.makespan_ms / 1000),
        "ttft_p50_ms": pct(ttfts, 50),
        "ttft_p95_ms": pct(ttfts, 95),
        "e2e_p50_ms": pct(e2es, 50),
        "e2e_p95_ms": pct(e2es, 95),
        "tpot_p50_ms": pct(tpots, 50),
        "kv_util_mean": (sum(u for _, u in result.kv_util_trace)
                         / max(1, len(result.kv_util_trace))),
        "prefix_hits": sum(1 for r in reqs if r.prefix_hit),
    }

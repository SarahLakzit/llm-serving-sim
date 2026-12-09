# Simulation model — every assumption, stated plainly

## Cost model (simulated model-time, NOT hardware measurements)

```
prefill time  = prompt_tokens * 0.05 ms          (compute-bound)
decode step   = 8 ms + 0.5 ms * batch_size        (bandwidth-bound)
```

The asymmetry is the whole point: a decode step reads the model weights
once no matter how many sequences are in the batch, so the *marginal* cost
of one more batched sequence (0.5 ms) is tiny next to the fixed step cost
(8 ms). Prefill is the opposite: it scales with tokens, so batching helps
it much less. These magnitudes are illustrative — chosen to be plausible
for a small model on one GPU — but every number in the results is
**model-time from this formula**, clearly labeled, never a measurement.

## Execution model

Iteration-level simulation. Each iteration:

1. newly arrived requests join the queue
2. the policy decides who may be admitted (subject to KV-cache space)
3. admitted requests run their prefill (sequential — one GPU)
4. one decode step advances every running request by one token;
   finished requests release their KV pages immediately
5. if nothing could run, time jumps to the next event (arrival or
   batch-fill timeout)

Requests are admitted only if their *worst-case* KV footprint
(prompt + full output length) fits — an **oracle** that guarantees no
preemption is ever needed. Real systems don't know output lengths; they
allocate pages as they grow and preempt or swap under pressure. This
simplification makes the simulator exact and deadlock-free, at the cost
of being slightly kinder than reality to every policy equally.

## Policies

- **fcfs** — one request at a time, to completion.
- **static** — when idle, wait until 8 requests queued or the oldest has
  waited 50 ms, then run that batch to completion. No admissions mid-batch:
  slots of requests that finish early stay idle (the known waste).
- **continuous** — admit the moment a slot and KV space free up; a request
  leaves the moment it finishes. This is iteration-level scheduling as in
  Orca/vLLM.
- **continuous_prefix** — continuous, plus a system-prompt prefix cache:
  the first request prefills the shared 100-token prefix; later requests
  skip it (they pay only their own tokens). Modeled as one shared prefix,
  not a general radix tree.

## Metrics

- **TTFT** — arrival → end of prefill (first token).
- **TPOT** — (finish − first token) / (output tokens − 1).
- **Throughput** — completed requests (or output tokens) / makespan.
- **KV utilization** — mean fraction of pages reserved, sampled per iteration.

## Known bugs caught by testing (documented for honesty)

1. **End-of-work deadlock** — the time-jump rule fired on the final
   iteration, after the last request finished. Fixed by exiting cleanly
   when no work remains.
2. **Time ran backward** — after a long batch, queued arrivals were "in
   the past" and the time jump moved the clock back, producing *negative*
   TTFTs. Fixed: time never decreases.
3. **Float-equality livelock** — the static batch-fill timeout check
   (`t - arrival >= 50`) missed by one ulp after t had been set to exactly
   `arrival + 50`, looping forever. Fixed with an epsilon.
4. **KV-full retry** — a queue blocked on KV space needed a retry path
   once running requests freed pages.

All four are covered by golden unit tests (`verification/test_p9.py`),
each timeline hand-computed from the formulas above.

## Not modeled

Preemption/swapping, chunked prefill, priority classes, speculative
decoding, general prefix trees, tokenizer effects, network overheads,
multi-GPU, real measured hardware numbers of any kind.

# Serve Fast · Inference engineering for a banking assistant

Fourth project in a series where I learn by building. [Think Small](https://github.com/kirankunapuli/llm-think-small) produced a small model that scores 152/200 on a frozen arithmetic benchmark. This one asks what it costs to serve that arithmetic inside a real assistant, and whether serving it faster changes what it answers.

**Status: design.** No numbers yet. Every result table below is empty on purpose; they get filled from runs, not estimates.

## What this is not

Not a vendor comparison. Not a benchmark of a frontier model. Not a cluster. Everything runs on one 24 GB card, on prompts from a public repository, scored by the same scorer that produced 152/200. If a claim in here cannot be reproduced in an afternoon on one machine, it does not belong here.

That constraint is deliberate. Most serving write-ups are either a paper measuring eight A100s or a vendor blog claiming a multiplier. There is very little in between that says: here are 40 prompts, here is the card, here is what changes when you turn each knob.

## The workload

The arithmetic in [Think Small](https://github.com/kirankunapuli/llm-think-small) is not academic. Tiered pricing with discounts and tax is a quote or an invoice. Unit conversion with a markup is a cross-currency charge. Weighted allocation with a remainder is a fee split or a settlement. Business-day arithmetic is a due date. That is the shape of the numbers a support or servicing assistant produces all day.

It also already contains a measured tradeoff. Same 40 questions, 768-token budget per response:

| Setting | Mean generated tokens | Strict score | Generation time |
| --- | ---: | ---: | ---: |
| Thinking off | 222 | 27/40 | 74 s |
| Thinking on | 458 | 27/40 | 176 s |

The same 27 correct answers are reachable with 2.1x fewer generated tokens and less than half the wall time. Token count is a cost driver that can move without moving quality, which makes this a fair subject for inference work: there is real headroom, and it is measurable on the same axis as quality.

## Two workload shapes, two different questions

A digital assistant serves two things that look alike and optimise in opposite directions.

| Shape | Example | Batch size | What dominates | Budget |
| --- | --- | --- | --- | --- |
| Interactive chat | customer asks why the EMI changed | 1 (honest config) | time to first token, then per-token | ~1 s to first token |
| Interactive voice / IVR | caller hears the shortfall amount | 1 | time to first token | ~400 ms |
| Bulk | nightly re-scoring of 100k reconciliations | 20+ | throughput, cost per item | none |

The same model, the same prompts, opposite conclusions. A configuration that doubles throughput and pushes p95 past a second is a batch-queue configuration, not a serving one. That is why every number below is reported with the queue it belongs to.

A voice turn budget is the tightest and the least forgiving: at 400 ms the caller has already heard a filler tone, and the arithmetic has to arrive before they repeat themselves. Chat hides latency far better than ears do.

## How this is actually solved in production

Short version of the prior art, so this project is placed rather than reinvented.

**Serving is memory-bound, not compute-bound.** In autoregressive decoding every input token keeps its key and value tensors alive. For LLaMA-13B that is up to 1.7 GB of KV cache for a single sequence, and the size is dynamic and unpredictable ([Kwon et al., 2023](https://blog.vllm.ai/2023/06/20/vllm.html)). Everything below follows from that one fact.

**Paged KV cache.** vLLM's PagedAttention stores the KV cache in fixed-size blocks, like virtual memory pages, so a request never reserves for a worst case it will not use. It reported up to 24x the throughput of HuggingFace `transformers` and 2.2–3.5x over TGI at launch, and it is now the shape most open serving stacks converge on ([arXiv:2309.06180](https://arxiv.org/abs/2309.06180)).

**Continuous batching.** Instead of forming a batch and waiting for the longest sequence, the scheduler admits and retires requests per decode step, so one long generation no longer holds a whole batch hostage.

**Prefix reuse.** SGLang's RadixAttention keeps the KV cache in a radix tree so two requests sharing a prompt prefix share the computed blocks, reporting up to 6.4x over prior systems on agent, RAG and multi-turn chat workloads ([arXiv:2312.07104](https://arxiv.org/abs/2312.07104)). vLLM ships the same idea as Automatic Prefix Caching.

**Disaggregation.** DistServe splits prefill from decode onto different GPUs, because the two phases want different resources and interfere with each other. Its framing — maximise the request rate that still meets both a TTFT and a TPOT constraint, i.e. *goodput* rather than raw throughput — is the right way to talk about a serving target ([arXiv:2401.09670](https://arxiv.org/abs/2401.09670), OSDI 2024). My three-row latency table is a one-machine sketch of the same idea.

**And the part this project actually tests.** Prefix caching is documented as not changing model outputs, and vLLM's block hash covers the parent block hash, the block's own tokens, and extra values such as LoRA IDs and **cache salts used to isolate caches in multi-tenant environments** ([vLLM prefix caching design](https://docs.vllm.ai/en/latest/design/prefix_caching.html)). The same page warns that a non-cryptographically-secure hash "can cause undefined behavior or even leak private information in multi-tenant environments", and the default changed to `sha256` in v0.11 for that reason.

So the isolation control exists and is documented. Whether an application uses it is another matter, and a cache that returns another customer's KV blocks produces an answer that looks completely normal. That is a correctness property worth a test, not a footnote.

## The questions, as hypotheses

Stated in advance so the runs can contradict them.

- **H1 — batch size trades latency for throughput, roughly linearly.** Decode is memory-bandwidth bound, so batching should raise tokens/s without raising per-token cost much, while p95 latency should grow with the queue length. Prediction: batch 20 wins throughput, loses the chat budget.
- **H2 — a correct prefix cache is free: same tokens, lower TTFT.** Prediction: variant A beats variant B on time to first token by roughly the prefill cost, with *identical* output.
- **H3 — the interesting failure is the one no chart shows.** Prediction: a naive cache key (hash the preamble only, ignore the profile) passes every timing test and fails an isolation test.

If H2 fails by changing tokens, that is a bug in the runtime or in my harness, not a finding. If H1 shows no latency penalty at batch 20, I have measured the wrong thing.

## Experiment 1 · batch size

Same 40 prompts from the [thinking check](https://huggingface.co/spaces/kirankunapuli/reasoning-slm-lab#results). Same model, same adapter, greedy, same generation cap. Only batch size changes. Plain `transformers`, deliberately, so the result does not depend on a serving framework.

| Batch | tok/s | Peak VRAM (GiB) | p50 latency (s) | p95 latency (s) | Strict score | Fits chat (~1 s)? | Fits voice (~400 ms)? |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | | | | | /40 | | |
| 4 | | | | | /40 | | |
| 20 | | | | | /40 | | |

The budget columns are what make this a decision table instead of a leaderboard. A row that helps throughput and fails both budgets is still a useful row — it is the batch queue.

Two details that change the number and are easy to hide:

- **Padded tokens.** Batches pad to the longest sequence in the batch. Throughput computed over padded tokens flatters large batches, so generated and padded tokens are reported separately.
- **Thinking on or off.** The 222-token configuration is the one a chat deployment would actually run. Batch sweeps are run on that, with one confirmation run at 458 tokens to check the ranking holds.

## Experiment 2 · shared prefix, and what must not change

Every request from a support assistant carries the same long preamble: system instructions, policy excerpts, product definitions, tool schemas, and the shape of the customer profile. That is hundreds of tokens of identical prefix on every turn.

Send the burst three ways:

- **A. Cold, 40 requests as they are.** Each request recomputes the whole prefix.
- **B. Warm, the same 40 sent again.** The prefix is cached; only the divergent tail is prefilled.
- **C. One early token changed.** The prefix no longer matches, so the cache misses and the cost returns to A. This is the control that proves the saving came from the cache and not from a warm GPU clock.

Then repeat on vLLM and SGLang and trace four things per request: prefill cost, KV allocation, decode scheduling, and eviction. Those are where the engines differ, and they are what a single throughput number hides.

### Variant D · the cache as a security boundary

Two customers share a system prompt and differ only at the point where their profile begins.

- **D. Interleaved tenants.** Requests for customer X and customer Y alternate, differing only in identity fields. Assert that no request ever hits a block belonging to the other.

Run it twice: once with the default configuration, once with a per-tenant cache salt (vLLM exposes `cache_salt` as an extra hash component; SGLang has its own tenant controls). A cache hit across tenants is a failing test, not a slower one — and in a bank it is the difference between a latency optimisation and a data incident.

This variant is the reason the project is worth writing up. Paged attention and continuous batching are well covered. The isolation property of prefix reuse is documented in a design note and almost never tested by the people deploying it.

### The two different kinds of score change

- A strict-score difference **across batch sizes** is a legitimate finding. Padding a batch to a common length can shift numerics. Report it, with the padding numbers that explain it.
- A strict-score difference **across a cache hit** is a defect. vLLM's own docs describe prefix caching as not changing model outputs; a correct cache returns the same KV values and therefore the same logits and the same greedy tokens.

Knowing which discrepancy is a finding and which is a bug is most of the skill in this kind of work, and both are easy to conflate into "noise".

## What gets measured

- **Throughput.** Generated tokens/s end to end and per sequence. Padded tokens counted separately.
- **Peak VRAM.** `torch.cuda.max_memory_allocated()` and `max_memory_reserved()` per configuration, not an estimate from parameter count. On vLLM and SGLang the figure is partly a configuration choice — they reserve a fixed fraction of the card up front (`gpu_memory_utilization`) — so a peak number is meaningless without `max_num_seqs`, block size, and that fraction recorded beside it. Report them together or not at all.
- **Latency.** Time to first token and total wall time per request, p50 and p95. Batch 20 improves throughput partly by making individual requests slower; which number matters depends on the queue.
- **Strict score.** Four tags in order, exact `Decimal` match on the final value — the model repo's scorer, unchanged.
- **Isolation.** Zero cross-tenant cache hits. Binary, and reported as a pass or fail rather than a rate.

## Threats to validity

Written before the runs, so they cannot be used as excuses afterwards.

- **One card, one driver, one afternoon.** Nothing here generalises to a multi-GPU deployment with tensor parallelism, where communication starts to dominate.
- **40 prompts is a small sample.** Good for paired comparisons (same prompts, different config) and bad for estimating a general accuracy. Any score change gets the whole 200-row benchmark before it is believed.
- **Warm clocks.** Every cold run is preceded by a discard run, and the first iteration of every configuration is discarded, because a T4 and a 3090 both boost differently when cool.
- **Greedy decoding only.** Sampling would add variance that swamps the differences being measured, at the cost of not saying anything about a production sampler.
- **Framework version sensitivity.** vLLM's default hash changed to `sha256` in v0.11 and the prefix-caching flags have moved; every run records the exact version.

## The prompts

The 40 questions are already in the model repository. Extended coverage follows the same generator, in the shapes this domain asks for:

- EMI amortisation, and the effect of a part-payment on the remaining schedule
- interest accrual across a mid-period rate change
- NACH return, bounce charge, and the reversal of both
- cross-currency charge with a markup and half-up rounding
- fee and GST breakdown on a statement line
- refund split across payment methods with a remainder
- settlement reconciliation between a ledger and a gateway report

Each has an exact expected value, which is why an accuracy check costs almost nothing to run beside every timing.

## Results log

Empty until run. One row per configuration, appended, with the prompts file hash and the stack versions.

| Date | Config | Engine | Batch | tok/s | peak GiB | p50 s | p95 s | score | cross-tenant hits |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| | | | | | | | | | |

## The Space

Public, at the end, and built only from run JSON — no hand-typed numbers.

- A config picker (batch × engine × thinking on/off) that redraws throughput against p95 latency, with the chat and voice budgets drawn as lines across the plot. The point is visual: the configurations that beat the budget sit on one side, the ones that do not sit on the other.
- A per-request timeline showing prefill, decode, and eviction for one prompt, so the cache saving is visible as a missing block rather than as a number.
- A "break the cache" toggle that flips the one early token and lets the reader watch TTFT jump back to cold.
- The tenant test as a pass/fail card, since a scatter plot cannot express "no leak".

## Roadmap

1. Harness that runs one configuration and writes a result JSON, reusing the scoring code from Think Small.
2. Batch 1 as reference, then 4 and 20. Fill Experiment 1, including the budget columns.
3. Shared-prefix burst A, B, C on `transformers`. That is the control for Experiment 2.
4. Repeat on vLLM, then SGLang, recording prefill, KV allocation, scheduling and eviction alongside the numbers.
5. Variant D on both engines, with and without a tenant salt.
6. Table and plot generators so this README and the Space fill themselves from the JSON runs.
7. Only once the baseline is understood: KV cache sizing, chunked prefill, speculative decoding, and what paged attention actually changes on these 40 prompts.
8. Stretch: the same prompts through a GGUF build under `llama.cpp`, comparing a training-stack runtime against a dedicated inference runtime on the same card.

## Series

- [CPQ Tool-Use Post-Training](https://github.com/kirankunapuli/cpq-tooluse-posttraining) · verifier-gated synthetic tool-call data for quoting and billing
- [Think Small](https://github.com/kirankunapuli/llm-think-small) · teaching a small model to reason before answering
- [Remember Long](https://github.com/kirankunapuli/llm-remember-long) · keeping context across sessions, and noticing when it is contradicted
- **Serve Fast** · inference engineering on the same workload

Built in public as a learning exercise. Single-machine benchmarks, synthetic prompts, no customer data, not a vendor comparison.

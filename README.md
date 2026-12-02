# Serve Fast · Inference engineering for a banking assistant

Fourth project in a series where I learn by building. [Think Small](https://github.com/kirankunapuli/llm-think-small) produced a small model that scores 152/200 on a frozen arithmetic benchmark. This one asks what it costs to serve that arithmetic inside a real assistant, and whether serving it faster changes what it answers.

**Status: design.** Nothing is built or measured yet. This README is the experiment I intend to run.

## The workload

The arithmetic in [Think Small](https://github.com/kirankunapuli/llm-think-small) is not academic. Tiered pricing with discounts and tax is a quote or an invoice. Unit conversion with a markup is a cross-currency charge. Weighted allocation with a remainder is a fee split or a settlement. Business-day arithmetic is a due date. That is the shape of the numbers a support or servicing assistant produces all day, which is why it is the right workload to optimise.

It also already contains a measured tradeoff. Same 40 questions, 768-token budget per response:

| Setting | Mean generated tokens | Strict score | Generation time |
| --- | ---: | ---: | ---: |
| Thinking off | 222 | 27/40 | 74 s |
| Thinking on | 458 | 27/40 | 176 s |

The same 27 correct answers are available at 2.1x fewer generated tokens and less than half the wall time. Token count is therefore a real cost driver that can move without changing quality — which makes this a fair subject for inference work.

## Two workload shapes, two different questions

A digital assistant serves two things that look alike and optimise differently.

**Interactive.** One customer, waiting. A chat reply has roughly a one-second budget before it feels broken; a voice IVR turn is closer to 400 ms to first token. Here batch size 1 is the only honest configuration, latency dominates, and throughput is irrelevant.

**Bulk.** A nightly run that re-scores a hundred thousand reconciliations, or regenerates explanations for every dispute opened today. Nobody is waiting. Throughput and cost per item dominate, and per-request latency can be terrible without anyone caring.

The same model, the same prompts, opposite conclusions. That is why this project reports both numbers for every configuration instead of picking a winner: the answer depends on which queue the request came from.

## Experiment 1 · batch size

Same 40 prompts from the [thinking check](https://huggingface.co/spaces/kirankunapuli/reasoning-slm-lab#results). Same model, same adapter, greedy decoding, same generation cap. Only the batch size changes.

| Batch | Throughput (tok/s) | Peak VRAM | p50 latency | p95 latency | Strict score | Fits a chat budget? |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1 | TBD | TBD | TBD | TBD | /40 | TBD |
| 4 | TBD | TBD | TBD | TBD | /40 | TBD |
| 20 | TBD | TBD | TBD | TBD | /40 | TBD |

The last column is the one that makes the table useful: it turns a throughput comparison into a deployment decision. A configuration that doubles throughput but pushes p95 past the budget is a batch-queue configuration, not a serving one.

This experiment runs in plain transformers, deliberately, so the numbers do not depend on a serving framework.

## Experiment 2 · shared prefix, and what it should not change

This is where an actual inference engine earns its place.

Every request from a support assistant carries the same long preamble: system instructions, policy excerpts, product definitions, tool schemas, and the shape of the customer profile. That is hundreds of tokens of identical prefix on every single turn.

Send the burst twice:

- **A.** All 40 prompts as they are.
- **B.** The same 40 with one early token changed, so the prefix no longer matches.

Compare time to first token and total time between A and B. The gap is the prefix cache working. Then repeat on vLLM and SGLang, whose hashed KV blocks and radix-tree matching reuse the computed prefix instead of recomputing it.

Trace four things per request: prefill cost, KV allocation, decode scheduling, and eviction. Those are where the engines differ, and they are exactly what a throughput number hides.

### The cache is a security boundary, not only a speed feature

This is the part that matters in banking and does not exist in a benchmark demo.

Two customers share a system prompt and differ only at the point where their profile begins. A cache key that hashes the whole sequence is safe. A cache key that hashes "the assistant preamble" and returns the KV block for the previous customer's profile is a data leak between two people who are not each other. Nothing in the response looks wrong; the answer is simply about the wrong account.

So the experiment gets a third variant:

- **C.** Two interleaved customers whose prompts differ only in identity fields, checking that no request ever hits a block belonging to the other.

A prefix cache that returns another tenant's KV is a defect, and it is the kind of defect that a latency chart will never show. Recording it as a test is the point.

### The claim to test

A prefix cache that is correct must produce *bit-identical* output to a cold run: same KV values, same logits, same greedy tokens. Any accuracy difference between A and B is a bug, not a tradeoff.

That is the opposite of Experiment 1. Padding a batch to a common length genuinely can shift numerics, so a strict-score change across batch sizes is a finding to report. A strict-score change across a cache hit is a defect to report. Knowing which is which is most of the skill.

## What gets measured

- **Throughput.** Generated tokens per second end to end, and per sequence. Padded tokens counted separately, because reporting throughput on padded batches flatters the large batch sizes.
- **Peak VRAM.** `torch.cuda.max_memory_allocated()` and `max_memory_reserved()` per configuration, not an estimate from parameter count. On vLLM and SGLang the figure is partly a configuration choice: they reserve a fixed fraction of the card up front (`gpu_memory_utilization`), so a peak-VRAM number is meaningless without `max_num_seqs`, block size, and that fraction recorded beside it. Report them together or not at all.
- **Latency.** Time to first token and total wall time per request, as p50 and p95. Batch 20 improves throughput by making individual requests slower; which number matters depends on the queue.
- **Strict score.** The same scorer the model repo uses: four tags in order, exact `Decimal` match on the final value. Run on every configuration, including the cache variants.

## The prompts

The 40 questions are already in the repository. Extended coverage follows the same generator, in the shapes this domain actually asks for:

- EMI amortisation and the effect of a part-payment
- interest accrual across a mid-period rate change
- NACH return with a bounce charge and the reversal
- cross-currency charge with a markup and rounding
- fee and GST breakdown on a statement line
- refund split across payment methods with a remainder
- settlement reconciliation between a ledger and a gateway report

Every one has an exact expected value, which is why the accuracy check is cheap to run beside every timing.

## Guardrails

- One configuration per run, written to JSON with device name, driver, torch and transformers versions, and the exact prompt-file hash.
- Same prompts, same order, same cap, greedy, no sampling.
- Score before comparing speeds. A run that is faster and wrong is a failed run, not a fast one.
- For a prefix-cache run, expect the same score. If it differs, stop and treat it as a correctness bug before looking at the timings.
- For the tenant variant, a cache hit across customers is a failing test, not a slower one.

## Roadmap

1. A harness that runs one configuration and writes a result JSON, reusing the scoring code from Think Small.
2. Batch 1 as the reference point, then 4 and 20. That is Experiment 1, with the latency-budget column filled in.
3. The shared-prefix burst, A and B, on the transformers runtime. That is the control for Experiment 2.
4. The same bursts on vLLM, then SGLang, recording prefill, KV allocation, scheduling and eviction alongside the numbers.
5. The tenant-isolation variant C on both engines.
6. A small table generator so this README fills itself from the JSON runs.
7. Then, only if the baseline is understood: KV cache sizing, continuous batching, and what paged attention changes on these 40 prompts.
8. Optional stretch: the same prompts through a GGUF build under `llama.cpp`, to compare a Python training-stack runtime against a dedicated inference runtime.

## Series

- [CPQ Tool-Use Post-Training](https://github.com/kirankunapuli/cpq-tooluse-posttraining) · verifier-gated synthetic tool-call data for quoting and billing
- [Think Small](https://github.com/kirankunapuli/llm-think-small) · teaching a small model to reason before answering
- [Remember Long](https://github.com/kirankunapuli/llm-remember-long) · keeping context across sessions, and noticing when it is contradicted
- **Serve Fast** · inference engineering on the same workload

Built in public as a learning exercise. Single-machine benchmarks, synthetic prompts, no customer data, not a vendor comparison.

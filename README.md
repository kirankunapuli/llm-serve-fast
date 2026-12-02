# Serve Fast · Inference engineering on Think Small

Fourth project in a series where I learn by building. [Think Small](https://github.com/kirankunapuli/llm-think-small) produced a small model that scores 152/200 on a frozen arithmetic benchmark. This one asks what it costs to serve, and whether serving it faster changes what it says.

**Status: design.** Nothing is built or measured yet. This README is the experiment I intend to run.

## The workload

Think Small already contains a natural tradeoff. On the same 40 questions, with a 768-token budget per response:

| Setting | Mean generated tokens | Strict score | Generation time |
| --- | ---: | ---: | ---: |
| Thinking off | 222 | 27/40 | 74 s |
| Thinking on | 458 | 27/40 | 176 s |

The same 27 correct answers are available at 2.1x fewer generated tokens and less than half the wall time. Token count is therefore a real cost driver here, and one I can move without changing model quality.

That makes this a good subject for inference work: the quality metric is already honest, the token counts are already measured, and the answers are exactly checkable.

## Experiment 1 · batch size

Same 40 prompts from the [thinking check](https://huggingface.co/spaces/kirankunapuli/reasoning-slm-lab#results).
Same model, same adapter, greedy decoding, same generation cap. Only the batch size changes.

| Batch | Throughput (tok/s) | Peak VRAM | p50 latency | p95 latency | Strict score |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | TBD | TBD | TBD | TBD | /40 |
| 4 | TBD | TBD | TBD | TBD | /40 |
| 20 | TBD | TBD | TBD | TBD | /40 |

This is the baseline, and it is deliberately runnable in plain transformers so the numbers do not
depend on a serving framework.

## Experiment 2 · shared prefix, and what it should not change

The second experiment is what motivates an actual inference engine.

The 40 prompts share a system message and a template, so they share a long token prefix. Send the
burst twice:

- **A.** All 40 prompts as they are.
- **B.** The same 40 with one early token changed, so the prefix no longer matches.

Compare time to first token and total time between A and B. The gap is the prefix cache doing its
job. Then do the same on vLLM and SGLang, whose hashed KV blocks and radix-tree matching reuse the
computed prefix rather than recomputing it.

Four things to trace per request: prefill cost, KV allocation, decode scheduling, and eviction.
Those four are where the engines differ, and they are what a throughput number hides.

**The claim to test.** A prefix cache that is correct must produce *bit-identical* output to a cold
run: same KV values, same logits, same greedy tokens. Any accuracy difference between A and B is a
bug, not a tradeoff.

That is a sharper claim than it sounds, and it is the opposite of Experiment 1. Padding a batch to
a common length genuinely can change numerics, so a strict-score change across batch sizes is a
finding to report. A strict-score change across a cache hit is a defect to report. Knowing which is
which is most of the skill.

## What gets measured

- **Throughput.** Generated tokens per second end to end, and per sequence. Padded tokens counted separately, because reporting throughput on padded batches flatters the large batch sizes.
- **Peak VRAM.** `torch.cuda.max_memory_allocated()` and `max_memory_reserved()` per configuration, not an estimate from parameter count. On vLLM and SGLang the figure is partly a configuration choice: they reserve a fixed fraction of the card up front (`gpu_memory_utilization`), so a peak-VRAM number is meaningless without `max_num_seqs`, block size, and that fraction recorded beside it. Report them together or not at all.
- **Latency.** Wall time per request, reported as p50 and p95. Batch 20 improves throughput by making individual requests slower; the number that matters depends on which one you are optimising.
- **Strict score.** The same scorer the model repo uses: four tags in order, exact `Decimal` match on the final value. Run it on every configuration.

The last row is the point. A throughput number without the accuracy beside it is not a result — it is a configuration that may or may not compute the same thing.

## The question that makes this interesting

Batching pads sequences to a common length. On this workload responses range from roughly 100 to 700 tokens, so a batch of 20 can spend most of its compute on padding. Padding also changes what the model sees at a position, and greedy decoding turns any numeric wobble into a different answer.

So the expected finding is: batch 20 wins on tokens per second, loses on latency, and may quietly change a few answers. The experiment is designed to catch that last effect rather than assume it away.

## Guardrails

- One configuration per run, written to JSON with device name, driver, torch and transformers versions, and the exact prompt file hash.
- Same prompts, same order, same cap, greedy, no sampling.
- Score before comparing speeds. A run that is faster and wrong is a failed run, not a fast one.
- For a prefix-cache run, expect the same score. If it differs, stop and treat it as a correctness bug before looking at the timings.
- Report padded tokens, unpadded tokens, and padding ratio for every batch size.

## Roadmap

1. A harness that runs one configuration and writes a result JSON, reusing the scoring code from Think Small.
2. Batch 1 as the reference point, then 4 and 20. That is Experiment 1.
3. The shared-prefix burst, A and B, on the transformers runtime. That is the control for Experiment 2.
4. The same two bursts on vLLM, then SGLang, recording prefill, KV allocation, scheduling and eviction alongside the numbers.
5. A small table generator so the README fills itself from the JSON runs.
6. Then, only if the baseline is understood: KV cache sizing, continuous batching, and what paged attention changes on these 40 prompts.
7. Optional stretch: the same prompts through a GGUF build under `llama.cpp`, to compare a Python training-stack runtime against a dedicated inference runtime.

## Series

- [CPQ Tool-Use Post-Training](https://github.com/kirankunapuli/cpq-tooluse-posttraining) · verifier-gated synthetic tool-call data
- [Think Small](https://github.com/kirankunapuli/llm-think-small) · teaching a small model to reason before answering
- [Remember Long](https://github.com/kirankunapuli/llm-remember-long) · keeping context across sessions, and noticing when it is contradicted
- **Serve Fast** · inference engineering on the same workload

Built in public as a learning exercise. Benchmarks are single-machine and not intended as vendor comparisons.

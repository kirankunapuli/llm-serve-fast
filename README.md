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

## The experiment

Same 40 prompts from the [thinking check](https://huggingface.co/spaces/kirankunapuli/reasoning-slm-lab#results). Same model, same adapter, greedy decoding, same generation cap. Only the batch size changes.

| Batch | Throughput (tok/s) | Peak VRAM | p50 latency | p95 latency | Strict score |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | TBD | TBD | TBD | TBD | /40 |
| 4 | TBD | TBD | TBD | TBD | /40 |
| 20 | TBD | TBD | TBD | TBD | /40 |

## What gets measured

- **Throughput.** Generated tokens per second end to end, and per sequence. Padded tokens counted separately, because reporting throughput on padded batches flatters the large batch sizes.
- **Peak VRAM.** `torch.cuda.max_memory_allocated()` and `max_memory_reserved()` per configuration, not an estimate from parameter count.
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
- Report padded tokens, unpadded tokens, and padding ratio for every batch size.

## Roadmap

1. A harness that runs one batch size and writes a result JSON, reusing the scoring code from Think Small.
2. Batch 1 as the reference point, then 4 and 20.
3. A small table generator so the README fills itself from the JSON runs.
4. Then, only if the baseline is understood: KV cache sizing, continuous batching, and what a paged attention implementation changes on the same 40 prompts.
5. Optional stretch: the same prompts through a GGUF build under `llama.cpp`, to compare a Python training-stack runtime against a dedicated inference runtime.

## Series

- [CPQ Tool-Use Post-Training](https://github.com/kirankunapuli/cpq-tooluse-posttraining) · verifier-gated synthetic tool-call data
- [Think Small](https://github.com/kirankunapuli/llm-think-small) · teaching a small model to reason before answering
- [Remember Long](https://github.com/kirankunapuli/llm-remember-long) · keeping context across sessions, and noticing when it is contradicted
- **Serve Fast** · inference engineering on the same workload

Built in public as a learning exercise. Benchmarks are single-machine and not intended as vendor comparisons.

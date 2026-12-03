# Serve Fast · A hands-on LLM inference engineering lab

How do you keep a customer-facing LLM responsive when a bulk job shares the same GPU? Serve Fast follows that question from a serial RTX 3090 baseline through KV cache sizing, queue replay, and runtime benchmarks. The model comes from [Think Small](https://github.com/kirankunapuli/llm-think-small), and its strict arithmetic scorer follows the model through each experiment.

**Status: working inference lab.** The RTX 3090 evidence includes a 40-prompt Transformers baseline and four eight-prompt vLLM and SGLang windows with and without concurrent bulk traffic — single runs, so the engine comparison is directional rather than statistically supported. The Space includes raw results. Repeats, the tenant test, and the output-changing experiments remain open.

**Written December 2026**, against the stack as it stands now — which is a different stack from the one these ideas are usually taught with.

## Work through the lab

The [engineering workbook](LAB.md) walks through prefill, decode, KV cache, continuous
batching, and latency SLOs. It includes launch commands for vLLM and SGLang, a shared
streaming benchmark, and a map from project evidence to inference engineering job responsibilities.

## The one-GPU test bench

Not a vendor comparison, not a cluster, not a frontier model. One 24 GB card, prompts from a public repository, scored by the scorer that produced 152/200. If a claim here cannot be reproduced in an afternoon on one machine, it does not belong here.

That constraint is the point. Most serving write-ups are a paper measuring eight accelerators or a vendor blog claiming a multiplier. Almost nothing says: here are 40 prompts, here is the card, here is what changes when you turn each knob — and here is which of those knobs is allowed to change the answer.

## How inference servers manage the token path

Three shifts, one line each, because the design below only makes sense against them.

**2023–24: make one GPU's KV cache efficient.** Decoding is memory-bound; for LLaMA-13B a single sequence's KV cache reached 1.7 GB, with size dynamic and unpredictable ([vLLM, 2023](https://blog.vllm.ai/2023/06/20/vllm.html)). PagedAttention stored it in fixed blocks like virtual-memory pages, up to 24x the throughput of HuggingFace `transformers` and 2.2–3.5x over TGI ([arXiv:2309.06180](https://arxiv.org/abs/2309.06180)). Continuous batching stopped one long generation holding a whole batch hostage.

**2024–25: reuse work across requests, then stop sharing a device between phases.** SGLang's RadixAttention kept KV in a radix tree so requests sharing a prefix shared the computed blocks, reporting up to 6.4x over prior systems ([arXiv:2312.07104](https://arxiv.org/abs/2312.07104)); vLLM shipped the same idea as Automatic Prefix Caching. DistServe split prefill from decode onto different devices and reframed the target as *goodput* — the request rate that still meets both a TTFT and a TPOT constraint — rather than raw throughput ([arXiv:2401.09670](https://arxiv.org/abs/2401.09670)).

**2025–26: the KV cache became a routable, offloadable, tiered object.** Servers ship as Kubernetes-native stacks where the router is inference-aware, the prefill and decode workers are separate deployments, and KV blocks move between them over RDMA rather than being recomputed (NVIDIA Dynamo is at 1.6.x/1.7.x, built around Gateway API inference-extension routing, disaggregated workers, and multi-tier KV offload — [docs](https://docs.nvidia.com/dynamo/latest/llms.txt)). Cache locality stopped being a property of a process and became a property of the fleet.

Which means the interesting question in 2026 is no longer "how do I make one GPU fast". It is **"given a cache with a budget, a priority, and a security boundary, what do I admit, what do I evict, and what must never happen."**

That question fits on one card. Shrinking the fleet to a single device removes the network and keeps every decision: what occupies KV, whose request waits, which blocks survive, and whether the answer moved. That is exactly the experiment this project runs.

## The workload

The arithmetic in [Think Small](https://github.com/kirankunapuli/llm-think-small) is not academic. Tiered pricing with discounts and tax is a quote or an invoice. Unit conversion with a markup is a cross-currency charge. Weighted allocation with a remainder is a fee split or a settlement. Business-day arithmetic is a due date. That is the shape of the numbers a support or servicing assistant produces all day.

It also already contains a measured tradeoff. Same 40 questions, 768-token budget per response:

| Setting | Mean generated tokens | Strict score | Generation time |
| --- | ---: | ---: | ---: |
| Thinking off | 222 | 27/40 | 74 s |
| Thinking on | 458 | 27/40 | 176 s |

The same 27 correct answers are reachable with 2.1x fewer generated tokens and less than half the wall time. Token count is a cost driver that moves without moving quality, which makes this a fair subject: there is real headroom, measured on the same axis as quality.

## Interactive, voice, and bulk traffic

Serving an assistant is not one traffic type. A bank runs both of these on the same hardware, at the same time:

| Class | Example | SLO | Failure mode if starved |
| --- | --- | --- | --- |
| Interactive | customer asks why the EMI changed | TTFT ≤ 1 s, TPOT ≤ 50 ms | caller repeats themselves, chat feels broken |
| Voice / IVR | caller hears the shortfall amount | TTFT ≤ 400 ms | dead air; the caller hangs up |
| Bulk | nightly re-score of 100k reconciliations | none | finishes late; nobody notices |

The 2023-era way to benchmark this was three isolated batch sizes. That measures a scheduler in a vacuum and answers a question nobody has: *what if only one kind of request existed*. The real constraint is **the bulk queue must not be able to destroy the interactive queue's p95**, because that is the failure a support organisation actually experiences at 11 a.m.

So the primary metric here is not tokens/s. It is **goodput: interactive requests per minute that met both SLOs, while the bulk queue saturates the card.** Throughput is reported beside it as the cost of protecting the SLO.

## Design decisions, and why

Written before the runs, in the order they bind.

**1. Start from the KV budget, not the weights.** On a 24 GB card the weights are not the binding constraint; concurrency is. Print KV bytes per sequence from the model config (`layers × kv_heads × head_dim × 2 × dtype_bytes × seq_len`) before running anything, then compute how many concurrent sequences fit in what is left. Every later number is a consequence of that arithmetic, and it is the number most write-ups omit.

**2. Measure the cache as a budget, not a speedup.** A prefix cache with a fixed block budget has an eviction policy. Under a bulk job with 100k distinct prefixes, the assistant's shared preamble is either pinned or evicted, and only one of those is a deployment. That is a policy experiment with a real tradeoff, and it is the single-GPU form of cache-aware routing.

**3. Split experiments by whether they are allowed to change the answer.** This is the spine of the project.

| Class | Examples | Expectation |
| --- | --- | --- |
| Output-neutral | prefix cache hit, resident-vs-cold execution | bit-identical tokens; a difference is a defect |
| Output-changing | batch padding, KV cache quantisation, constrained decoding | may move tokens; a difference is a finding to be scored |

Conflating those two produces "it's just noise", which is how a correctness bug survives a performance review. vLLM's own documentation states that prefix caching "won't change model outputs" ([design note](https://docs.vllm.ai/en/latest/design/prefix_caching.html)), which makes a token change there a bug in the runtime or in my harness — not a tradeoff to accept.

**4. Treat the cache as a security boundary.** That same page documents block hashes that include **cache salts to isolate caches in multi-tenant environments**, and warns that a non-cryptographically-secure hash "can cause undefined behavior or even leak private information in multi-tenant environments" — which is why the default moved to `sha256`. The control exists and is documented. Whether an application sets it is a different question, and a cache that returns another customer's KV produces an answer that looks entirely normal. In a bank that is the difference between an optimisation and an incident, so it is a test, not a footnote.

**5. Prefer techniques that are exact by construction.** Speculative decoding with verification returns the same distribution it would have sampled from; a draft that is wrong costs time, not correctness. That makes it safe to add under a "must not change the answer" requirement, unlike almost every other speed knob. For formulaic traces it is also unusually effective, because the reasoning text reuses phrases from the prompt and the schema.

**6. Change one thing per run, and record the stack.** Every result carries device, driver, torch/transformers/vLLM versions, prompt-file hash, and the exact flags. vLLM's default hash algorithm changed in v0.11; prefix-caching flags move between releases. A result without its flags is an anecdote.

## Experiment 1 · mixed workload and admission control

Two queues, one card. The bulk queue is always saturated, because that is the realistic daytime condition.

| Policy | Interactive goodput (req/min in SLO) | Interactive p95 TTFT | Bulk tok/s |
| --- | ---: | ---: | ---: |
| No admission control | | | |
| Strict priority (bulk preempted) | | | |
| Reserved slot for interactive | | | |
| Chunked prefill + priority | | | |

The interesting row is the last. Prefill is the phase that blocks a decode step, so a bulk request's long prompt can stall an interactive token even when it is not scheduled "ahead" of it. Chunked prefill exists to bound that stall. Whether it costs bulk throughput is the number to report.

Hypothesis, stated so it can be wrong: strict priority maximises interactive goodput and wastes the card when interactive traffic is idle; a reserved slot gets most of the benefit at a fraction of the bulk cost. If the reserved slot is within noise of strict priority, that is the answer and the project can say so in one line.

## Experiment 2 · cache budget, eviction, and what must not be evicted

Every request from a support assistant carries the same long preamble: system instructions, policy excerpts, product definitions, tool schemas, and the shape of the customer profile. Hundreds of tokens, identical, every turn.

| Run | Setup | Measure |
| --- | --- | --- |
| A | Cold, 40 requests | baseline TTFT |
| B | Warm, same 40 | TTFT saving = prefill cost |
| C | One early token changed | cost returns to A; proves the saving is the cache |
| D | A + 100k distinct bulk prefixes interleaved | does the preamble survive? |

Run D twice: default eviction, then the preamble pinned or reserved. Report bulk throughput lost to the pinning. "Reuse a prefix" is trivial; "keep the right prefix resident under pressure" is the operating question, and it is the same question a fleet router answers when it sends a request to the replica that already holds the blocks.

## Experiment 3 · variant D, the cache as a tenant boundary

Two customers share a system prompt and differ only where their profile begins. Requests for X and Y alternate.

Assert: **zero cross-tenant cache hits.** Run once with defaults, once with a per-tenant cache salt (vLLM exposes `cache_salt` as an extra hash component; SGLang has its own tenant controls). Report as a pass or a fail, never as a rate — a 0.1% leak rate on a bank's traffic is not a percentage, it is customers.

## Experiment 4 · the output-changing knobs, scored honestly

Each of these can move tokens, and each is reported against the full 200-row benchmark, not the 40-question set.

| Knob | Why it might change the answer | Expected |
| --- | --- | --- |
| FP8 KV cache | halves KV memory; quantises the attention state | small drift, possibly 0 |
| Batch padding at 20 | padded positions shift the reduction order | small drift |
| Constrained decoding on the tag grammar | invalid continuations are masked, so greedy can pick a different token | possibly large on the 1/200 malformed case |
| Speculative decoding (verified) | none by construction | must be identical |

That last row is a control on the control: if speculative decoding changes output, the implementation is wrong, because verification is supposed to make it distributionally exact.

The format result deserves its own line. The tuned model produced 199/200 valid traces and 1/200 that hit the cap. Constrained decoding should take the first number to 200/200 and change the second — but "should" is a hypothesis, so it gets scored.

## What gets measured

- **Goodput.** Interactive requests/min meeting both TTFT and TPOT SLOs, under saturation. The headline number.
- **Throughput.** Generated tokens/s end to end and per sequence, with padded tokens counted separately. Throughput computed over padded tokens flatters large batches.
- **KV occupancy.** Allocated blocks, peak, and eviction rate — the quantity every other measurement is downstream of.
- **Peak VRAM.** `torch.cuda.max_memory_allocated()` and `max_memory_reserved()`, not an estimate from parameter count. On vLLM and SGLang this is partly a configuration choice (`gpu_memory_utilization` reserves a fraction up front), so a peak number is meaningless without `max_num_seqs`, block size, and that fraction recorded beside it.
- **Latency.** TTFT and TPOT, p50 and p95. TPOT is the one that decides whether a streamed answer feels like thinking or like stalling.
- **Strict score.** Four tags in order, exact `Decimal` match — the model repo's scorer, unchanged.

## Threats to validity

Written before the runs so they cannot become excuses afterwards.

- **One card.** Nothing generalises to tensor parallelism, where collective communication starts to dominate, or to a fleet where KV crosses a network.
- **40 prompts is small.** Fine for paired comparisons (same prompts, different config), inadequate for estimating general accuracy. Any score change gets the full 200 rows.
- **Synthetic saturation.** My bulk queue is generated, not a real reconciliation backlog. Real backlogs have correlated prefixes; mine may be more adversarial or less.
- **Warm clocks.** A discard run precedes every cold run; the first iteration of every configuration is dropped. A T4 and a 3090 both boost differently when cool.
- **Greedy only.** Sampling would add variance that swamps the differences being measured, at the cost of saying nothing about a production sampler.
- **Version drift.** Every result records exact versions and flags; none of these numbers should be trusted against a different release.

## The prompts

The 40 questions are already in the model repository. Extended coverage follows the same generator, in the shapes this domain asks for:

- EMI amortisation, and the effect of a part-payment on the remaining schedule
- interest accrual across a mid-period rate change
- NACH return, bounce charge, and the reversal of both
- cross-currency charge with a markup and half-up rounding
- fee and GST breakdown on a statement line
- refund split across payment methods with a remainder
- settlement reconciliation between a ledger and a gateway report

Each has an exact expected value, which is why an accuracy check costs almost nothing beside every timing.

## Results log

The [serial RTX 3090 run](spaces/serve-fast/gpu-baseline.json), [paired prefix probe](spaces/serve-fast/gpu-prefix.json) and four [engine runs](spaces/serve-fast/engine-runs.json) record the prompt hash, Think Small scorer revision, flags, stack versions, and per-request timings. All numbers below come from one RTX 3090, torch 2.14.1+cu130, transformers 5.17.0, driver 621.40.

**Serial baseline, 40 prompts, 768-token budget.** 32/40 strict, TTFT p50 55.4 ms / p95 65.6 ms, TPOT p50 47.8 ms, 20.6 generated tok/s, peak VRAM 10.26 GB allocated of 10.32 GB reserved.

**Mixed workload, 8 interactive prompts plus 4 bulk workers.** `TRITON_ATTN` on both engines because Turing has no FlashAttention path.

| Engine | Mixed? | Strict | Goodput /min | p95 TTFT | Bulk tok/s |
| --- | --- | ---: | ---: | ---: | ---: |
| vLLM 0.34.0 | no | 7/8 | 26.5 | 141 ms | — |
| vLLM 0.34.0 | yes | 7/8 | 26.3 | 125 ms | 93.6 |
| SGLang 1.0.0 | no | 7/8 | 2.5 | 966 ms | — |
| SGLang 1.0.0 | yes | 7/8 | **0.0** | **3177 ms** | 55.6 |

vLLM absorbed 93.6 bulk tokens/s while interactive goodput stayed flat at 26.3/min and p95 TTFT fell. SGLang's tail tripled and its goodput went to zero. `engine-comparisons.json` confirms 8/8 identical text and 0 score flips in both engines, so the collapse is latency, not a correctness difference.

**Read that table with its sample size.** n=8, one window per configuration, no repeats. The per-request timings support "vLLM held the SLO and SGLang did not on this card in this configuration" and nothing finer — no confidence interval, no claim that one engine is faster in general. `serve_bench.py --repeat 3` now records the spread and warns when strict success differs across windows; the engine rows above were collected before that flag existed and are labelled single-run wherever they appear.

**The prefix probe is a null result, and that is the finding.** Cold TTFT 56.3 ms median, reused-prefix 57.8 ms, early-token-mutated 53.2 ms over 4 prompts, with `same_output_tokens` true in all four. Eager `transformers` has no paged KV store, so passing `past_key_values` saves no measurable prefill: the probe measures Python and launch overhead. It is reported because a cache experiment that shows nothing on an engine without a cache is evidence that the saving belongs to the engine, not to the prompt. Both engines in the table above run with prefix caching enabled, which is where the experiment becomes meaningful.


## Interactive lab and reproducible evidence

The first Space is private. Its benchmark and simulation results are rendered from generated JSON.

- **A budget simulator you can drive.** Sliders for card size, KV dtype, context length, and block budget; the page draws how many concurrent sequences fit and what that does to p95. Same arithmetic as step 1 of the roadmap, so the reader can check it by hand.
- **The saturation replay.** Two queues filling a timeline, with the interactive requests coloured by whether they met the SLO. Switching the admission policy replays the same trace, so the difference is visible as colour, not as a table.
- **A "break the cache" toggle** that flips the one early token and lets the reader watch TTFT jump back to cold.
- **A tenant test card**, pass or fail, because a scatter plot cannot express "no leak".

## Run and inspect

```bash
python3 -m unittest -v
python3 simulate.py --out spaces/serve-fast/simulation.json
python3 kv_budget.py spaces/serve-fast/model-config.json --reserved-gib 12
python3 -m http.server 8000 --bind 127.0.0.1 --directory spaces/serve-fast
```

At `http://localhost:8000`, compare policies on the same arrival trace and change the
KV budget. The cache panel uses an LRU simulation with a 128-block budget. Its early-token
toggle shows a cold lookup under the simulator's cache model. It does not measure GPU TTFT.

Run the serial baseline with the CUDA-capable Think Small environment, the local merged
checkpoint, and the frozen test split. The scorer is imported unchanged from the sibling
Think Small checkout. The run loads local weights and can run offline.

```bash
HF_HUB_OFFLINE=1 ../llm-think-small/.venv/bin/python benchmark.py \
  --model ../llm-think-small/out/reasoning-v2/merged \
  --data /path/to/frozen/test.jsonl --out spaces/serve-fast/gpu-baseline.json
```

For the prefix probe, run the same command with
`--limit 4 --max-new-tokens 32 --prefix-probe --out spaces/serve-fast/gpu-prefix.json`.
The cap makes the probe a token-parity check. Warm timing starts with the reused KV
already available and excludes materializing and copying that cache. The probe's
70-token prefix is short, and the measured first-token results did not show a speedup.

### Private Hugging Face Space

[Open Serve Fast](https://huggingface.co/spaces/kirankunapuli/serve-fast).
The Space hosts the calculator, replay, and benchmark evidence as static files.
Hugging Face reads `sdk: static` and `app_file: index.html` from the Space README.
The GPU model remains local. Update the Space after regenerating the evidence.

```bash
hf upload kirankunapuli/serve-fast spaces/serve-fast . --repo-type space
```

For a new deployment, create the Space with the Static HTML SDK and Private visibility
before uploading. Open its Files tab to inspect the shipped data and frontend.

## Roadmap

1. KV budget script (bytes/sequence, sequences that fit) and the harness that runs one configuration into a result JSON. Reuse the scoring code from Think Small.
2. Experiment 1 on `transformers` semantics first — no admission control, then a reserved slot — so the effect is understood before a scheduler hides it.
3. Experiment 2 A/B/C on `transformers`. Establish the prefill saving and prove it is the cache.
4. Move to vLLM, then SGLang: repeat 1 and 2 with real schedulers, and fill the eviction and KV-occupancy columns.
5. Experiment 3, the tenant variant, on both engines, with and without a salt.
6. Experiment 4: FP8 KV, padding, constrained decoding, verified speculative decoding — each scored on 200 rows.
7. Table and plot generators so this README and the Space fill themselves from the JSON.
8. Stretch: the same prompts through a GGUF build under `llama.cpp`, comparing a training-stack runtime against a dedicated inference runtime on one card.

## Series

- [CPQ Tool-Use Post-Training](https://github.com/kirankunapuli/cpq-tooluse-posttraining) · verifier-gated synthetic tool-call data for quoting and billing
- [Think Small](https://github.com/kirankunapuli/llm-think-small) · teaching a small model to reason before answering
- [Remember Long](https://github.com/kirankunapuli/llm-remember-long) · keeping context across sessions, and noticing when it is contradicted
- **Serve Fast** · inference engineering on the same workload

Built in public as a learning exercise. Single-machine benchmarks, synthetic prompts, no customer data, not a vendor comparison.

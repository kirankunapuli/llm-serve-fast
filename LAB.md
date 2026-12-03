# Serve Fast · An inference engineer’s bench

Follow one request from HTTP arrival to the last streamed token. Then put that same request next to a long batch job and find out which part of the token path changed.

## 1. Establish a latency and correctness baseline

Start with the [RTX 3090 run](spaces/serve-fast/gpu-baseline.json). The serial Transformers run used the merged BF16 Think Small checkpoint, 40 seeded prompts, greedy decoding, and a 768-token cap. It scored 32/40. The harness clocks **time to first token (TTFT)** and **time per output token (TPOT)** separately.

- **Prefill** processes input tokens and builds the attention state. Long prompts add work here.
- **Decode** repeatedly advances active sequences by one token. Timestamps expose pauses between streamed chunks.
- **KV cache** stores keys and values from earlier tokens. The memory budget limits how many active sequences the server can hold.
- **Continuous batching** adds and removes requests at decoding-step boundaries. **Chunked prefill** spreads a long prompt across scheduling steps so decode can make progress between chunks.
- **Goodput** counts interactive requests that meet both latency targets. Bulk throughput alone can rise while customers wait longer.

The 70-token prefix probe preserved all generated token IDs across four capped outputs. Cold and warm median TTFT were about 56 and 58 ms. That short-prefix test found no speedup, even though the outputs matched. Warm timing assumes the cache is already available.

## 2. Serve the existing checkpoint

Use isolated engine environments. The CUDA and PyTorch versions are part of the experiment.
Keep the weights at their existing path and use the archived test split. Engine dependencies can take several GB.
The lab targets vLLM 0.34.0 and SGLang 1.0.0. Resolve both separately with `uv`.

```bash
python3 -m venv .venv
python3 -m venv .venv-sglang
uv pip install --python .venv/bin/python 'vllm==0.34.0'
uv pip install --python .venv-sglang/bin/python 'sglang==1.0.0'
```

On this workstation, the package cache can live on `/mnt/e`. With
`UV_LINK_MODE=symlink`, keep that cache in place while using these environments.

```bash
checkpoint=$(realpath ../llm-think-small/out/reasoning-v2/merged)
# Activate the vLLM environment, then start the server.
./launch-engine.sh vllm "$checkpoint"
# After stopping vLLM, activate the SGLang environment and start its server.
./launch-engine.sh sglang "$checkpoint"
```

The launcher binds loopback and starts in offline mode. Read the engine startup log for the model class, BF16 dtype, attention backend, GPU memory allocation, and KV capacity. Record the exact engine version and command before the first request. Both servers receive the same locally rendered token IDs through the streaming Completions endpoint. The run records a hash of the prompt IDs. [vLLM Gemma 4 recipe](https://docs.vllm.ai/projects/recipes/en/stable/Google/Gemma4.html) · [SGLang Gemma 4 recipe](https://github.com/sgl-project/sglang/blob/main/docs/cookbook/autoregressive/Google/Gemma4.mdx)

### Diagnose startup before measuring the engine

Keep the readiness log separate from request timing. A process can resolve the architecture
and load the weights before it fails during KV profiling, CUDA graph capture, or a kernel
warm-up. The RTX 3090 is Ampere (SM 8.6). The vLLM launcher defaults to PyTorch sampling
after FlashInfer's sampling JIT reported incompatible CUDA compiler and toolkit headers
in this environment. The SGLang 1.0 diagnostic path can disable the prefill and decode CUDA
graphs separately. With wheel-provided CUDA on this workstation, the linker also needed
`CUDA_HOME` pointed at the environment's `nvidia/cu13` directory, its `lib64` mapped to `lib`,
and an unversioned `libcudart.so` pointing to the installed versioned runtime library. These
links are managed inside the engine environment. Record these choices alongside the result because they change the runtime.

## 3. Replay comparable traffic

From a second terminal, run the client through Think Small’s Python environment. Set `engine` to the active backend and `data` to the frozen split.

```bash
engine=vllm
checkpoint=$(realpath ../llm-think-small/out/reasoning-v2/merged)
data="$HOME/.cache/huggingface/hub/datasets--kirankunapuli--verified-reasoning-traces/snapshots/336097ddd7ecf2f8ea0f1c5a3764572c3b068acd/test.jsonl"
../llm-think-small/.venv/bin/python serve_bench.py \
  --backend "$engine" --engine-label "$engine (replace with exact version and flags)" \
  --checkpoint "$checkpoint" --data "$data" --limit 40 \
  --out "results/${engine}-idle.json"
```

Repeat with `--bulk 8 --unique-bulk-prefixes` and a new output path. Interactive arrivals follow a fixed interval. Bulk workers submit a replacement as soon as a request finishes. Use the dispatch-delay field to detect client-side contention before treating a latency change as a scheduler effect. A tightly shared bulk prompt measures a different cache workload, so record the unique-prefix flag.

| Question | Change one variable | Inspect |
| --- | --- | --- |
| Does prefill delay an active decode? | Change the vLLM batched-token budget with the same arrival trace | p95 TTFT and TPOT alongside bulk completion throughput |
| Does priority protect the customer queue? | Start vLLM with `--scheduling-policy priority` and send `--priority` in the client | Goodput and the bulk cost of protecting it |
| Does prefix reuse help? | Restart with prefix reuse disabled, then replay with reuse enabled | Cache counter deltas, TTFT and strict score |
| What carries across engines? | Replay the same workload in SGLang | Prefix reuse, output quality, dispatch delay, and the latency distributions |

**Read the measurement boundaries.** Client TTFT begins when a request is dispatched and ends at the first non-empty text chunk. Network and SSE buffering are included. TPOT is estimated from first-to-last visible chunks and reported output-token count. An engine can group tokens into one chunk. The client does not infer token-ID parity from matching text. Goodput uses TTFT ≤ 1 s and TPOT ≤ 50 ms. Confirm saturation with server telemetry before calling the bulk run saturated. [vLLM scheduler reference](https://docs.vllm.ai/en/stable/cli/serve/) · [vLLM prefix cache design](https://docs.vllm.ai/en/latest/design/prefix_caching/)

### Automate a repeatable run

`run-engine-lab.sh` starts the selected server, polls readiness, runs the idle and mixed
benchmarks, preserves the logs, and shuts down the server. For a quick integration check
set `LAB_PROMPTS=4 LAB_MAX_TOKENS=32 LAB_BULK_WORKERS=2`. The short cap validates plumbing
and streaming, while full scoring uses the default 768-token budget.

```bash
./run-engine-lab.sh vllm .venv "$checkpoint" "$data" vllm-fcfs \
  --enforce-eager --enable-prefix-caching --attention-backend TRITON_ATTN
./run-engine-lab.sh sglang .venv-sglang "$checkpoint" "$data" sglang-default \
  --disable-decode-cuda-graph --disable-prefill-cuda-graph \
  --attention-backend triton --sampling-backend pytorch
python3 publish_evidence.py results/vllm-fcfs-{idle,mixed}.json results/sglang-default-{idle,mixed}.json
```

## Read the first engine results

Both engines replayed the same eight interactive prompts, using the same input token IDs
and the same strict scorer. For each engine, all eight responses matched exactly as text
between its interactive-only and mixed runs. Each run scored 7/8. Under four concurrent
bulk workers, vLLM completed about 94 bulk tokens/s and SGLang about 56 bulk tokens/s.
The results characterize these eager/Triton configurations on this GPU. At eight samples,
p95 is the slowest request, and the short run can include early kernel and cache effects.
Compare repeated trials before attributing a gap to scheduler design.

On macOS, the simulator, unit tests, and static preview run locally with Python 3.
The recorded NVIDIA/CUDA engine experiments run on the RTX 3090 host. The committed
JSON lets you inspect those runs from the Mac without the model weights.

## What the work demonstrates in an interview

Current role examples were checked on December 3, 2026. These are examples of the work teams advertise.

| Role | Technical question to answer from this lab |
| --- | --- |
| Applied AI Engineer | How did I catch a format or arithmetic regression when changing the model’s serving path? Where does validation live in a tool-using product? [OpenAI Applied AI](https://openai.com/careers/search/?c=applied-ai-engineering) |
| Inference Systems Engineer | Where does p95 latency rise under mixed traffic? Does the evidence point to the client, queue, prefill, or decode? [Anthropic Inference Systems](https://job-boards.greenhouse.io/anthropic/jobs/5224564008) |
| Inference Engine Engineer | Why do KV allocation and batch scheduling interact? Which change should affect latency while preserving the output? [Anthropic Inference Engine](https://job-boards.greenhouse.io/anthropic/jobs/5418323008) |
| Inference Runtime / Infrastructure Engineer | How do I record a workload, reproduce a configuration, qualify output correctness, and roll back a regression? [OpenAI GPT Infrastructure](https://openai.com/careers/software-engineer-gpt-infrastructure-san-francisco/) |

This lab exercises reproducibility, latency instrumentation, workload design, and correctness evaluation on one GPU. Fleet routing, autoscaling, cross-device collectives, roofline profiling, and custom CUDA kernels are distinct systems work that the current evidence does not cover.

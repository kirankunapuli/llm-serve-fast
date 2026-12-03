---
title: Serve Fast · LLM Inference Engineering
colorFrom: indigo
colorTo: blue
sdk: static
app_file: index.html
short_description: KV budget, queue policy and vLLM vs SGLang on one RTX 3090
---

# Serve Fast : One GPU, Two Workloads

**26.3 interactive requests per minute held inside the latency target while four bulk workers streamed 93.6 tokens per second beside them.** Same eight rendered prompts, same strict arithmetic scorer, streamed over HTTP from vLLM 0.34.0 on an RTX 3090.

**0.0 per minute under the same mix on SGLang 1.0.0**, with p95 first-token latency of 3,177 ms. Both engines returned identical text on all eight prompts and flipped no scores, so the difference is scheduling, not correctness. Four eight-prompt windows, one per configuration — directional rather than statistically supported, and the page says so.

The middle of the page is live: the KV budget arithmetic for a hybrid attention config, four scheduler policies replayed against a discrete-event model, and an LRU prefix cache you can pin or invalidate.

[Source](https://github.com/kirankunapuli/llm-serve-fast) · [The model it serves](https://huggingface.co/kirankunapuli/gemma-4-e2b-think-small) · [How that model was trained](https://huggingface.co/spaces/kirankunapuli/reasoning-slm-lab) · [Sibling lab: memory](https://huggingface.co/spaces/kirankunapuli/remember-long)

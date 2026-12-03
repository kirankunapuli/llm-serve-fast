#!/usr/bin/env bash
set -euo pipefail

if (( $# < 2 )); then
  echo "Usage: $0 {vllm|sglang} /path/to/checkpoint [engine flags...]" >&2
  exit 2
fi

engine=$1
checkpoint=$(realpath "$2")
shift 2
if [[ ! -s "$checkpoint/config.json" ]]; then
  echo "Expected an existing Hugging Face checkpoint directory: $checkpoint" >&2
  exit 2
fi

export HF_HUB_OFFLINE=1
case "$engine" in
  vllm)
    export VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0}
    exec vllm serve "$checkpoint" --host 127.0.0.1 --port 8000 \
      --served-model-name think-small --dtype bfloat16 --max-model-len 4096 \
      --gpu-memory-utilization 0.85 --max-num-seqs 16 "$@"
    ;;
  sglang)
    # SGLang 1.0 exposes separate graph controls for prefill and decode.
    exec sglang serve --model-path "$checkpoint" --host 127.0.0.1 \
      --port 8000 --served-model-name think-small --dtype bfloat16 --context-length 4096 \
      --mem-fraction-static 0.8 --max-running-requests 16 --enable-metrics "$@"
    ;;
  *)
    echo "Unknown engine: $engine" >&2
    exit 2
    ;;
esac

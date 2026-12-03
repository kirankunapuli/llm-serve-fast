#!/usr/bin/env bash
# Execute one engine experiment and retain its log and measurements.
set -euo pipefail

if (( $# < 5 )); then
  echo "Usage: $0 {vllm|sglang} ENGINE_VENV CHECKPOINT TEST_JSONL RUN_NAME [engine flags...]" >&2
  exit 2
fi
engine=$1
engine_venv=$(realpath "$2")
checkpoint=$(realpath "$3")
data=$(realpath "$4")
run_name=$5
shift 5
client_python=${CLIENT_PYTHON:-../llm-think-small/.venv/bin/python}
mkdir -p results
log="results/$run_name-server.log"
if curl -fsS --max-time 1 http://127.0.0.1:8000/health >/dev/null 2>&1; then
  echo "An engine is already listening on port 8000" >&2
  exit 1
fi
version=$("$engine_venv/bin/python" -c 'import importlib.metadata,sys; print(importlib.metadata.version(sys.argv[1]))' "$engine")
printf -v launch_flags '%q ' "$@"
PATH="$engine_venv/bin:$PATH" setsid ./launch-engine.sh "$engine" "$checkpoint" "$@" >"$log" 2>&1 &
server=$!
trap 'kill -TERM -- "-$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true' EXIT
ready=false
for ((attempt=0; attempt<300; attempt++)); do
  if ! kill -0 "$server" 2>/dev/null; then
    tail -35 "$log" >&2
    exit 1
  fi
  if curl -fsS --max-time 2 http://127.0.0.1:8000/health >/dev/null 2>&1; then
    ready=true
    break
  fi
  sleep 2
done
if [[ "$ready" != true ]]; then
  echo "Server readiness timed out. See $log" >&2
  exit 1
fi
base_args=(--backend "$engine" --engine-label "$engine $version $launch_flags"
           --checkpoint "$checkpoint" --data "$data"
           --limit "${LAB_PROMPTS:-40}" --max-new-tokens "${LAB_MAX_TOKENS:-768}"
           --interval "${LAB_ARRIVAL_INTERVAL:-1}" --repeat "${LAB_REPEAT:-1}")
if [[ "${LAB_PRIORITY:-0}" == 1 ]]; then
  base_args+=(--priority)
fi
HF_HUB_OFFLINE=1 "$client_python" serve_bench.py "${base_args[@]}" --out "results/$run_name-idle.json"
if [[ "${LAB_REPEAT:-1}" == 1 ]]; then
  echo "note: single measurement window; set LAB_REPEAT=3 for a spread before comparing engines" >&2
fi
if [[ "${LAB_BULK_WORKERS:-8}" != 0 ]]; then
  HF_HUB_OFFLINE=1 "$client_python" serve_bench.py "${base_args[@]}" \
    --bulk "${LAB_BULK_WORKERS:-8}" --unique-bulk-prefixes --out "results/$run_name-mixed.json"
fi

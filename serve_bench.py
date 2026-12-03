"""Replay an interactive workload against a local OpenAI-compatible inference server."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from statistics import median
from threading import Event
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

from benchmark import latency_summary


def completion(base_url, model, prompt, cap, scheduled_at, workload, priority=None):
    payload = dict(model=model, prompt=prompt, temperature=0, max_tokens=cap, stream=True,
                   stream_options={"include_usage": True})
    if priority is not None:
        payload["priority"] = priority
    request = Request(f"{base_url}/v1/completions", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    started = time.monotonic()
    pieces = []
    first = last = None
    usage = None
    finish = None
    with urlopen(request, timeout=120) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if event.get("error"):
                raise RuntimeError(str(event["error"]))
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                finish = choice.get("finish_reason") or finish
                text = choice.get("text", "")
                if text:
                    last = time.monotonic()
                    if first is None:
                        first = last
                    pieces.append(text)
    if first is None or usage is None or finish is None:
        raise RuntimeError("server did not provide text, usage, and a finish reason")
    tokens = usage["completion_tokens"]
    return dict(workload=workload, text="".join(pieces), output_tokens=tokens, usage=usage,
                dispatch_seconds=started-scheduled_at, ttft_seconds=first-started,
                tpot_seconds=(last-first)/(tokens-1) if tokens > 1 and len(pieces) > 1 else None,
                elapsed_seconds=time.monotonic()-started, finish_reason=finish)


def schedule(fn, arrival, *args):
    time.sleep(max(0, arrival-time.monotonic()))
    return fn(arrival, *args)


def metric_snapshot(base_url):
    try:
        with urlopen(f"{base_url}/metrics", timeout=5) as response:
            return [
                line for line in response.read().decode().splitlines()
                if not line.startswith("#")
                and any(field in line for field in ("prefix_cache", "kv_cache_usage", "num_requests"))
            ]
    except (URLError, TimeoutError):
        return []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("vllm", "sglang"), required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="think-small")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--think-small", type=Path, default=Path("../llm-think-small"))
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--interval", type=float, default=1)
    parser.add_argument("--bulk", type=int, default=0, help="number of in-flight bulk workers")
    parser.add_argument("--unique-bulk-prefixes", action="store_true",
                        help="prevent request-specific bulk suffixes from sharing KV")
    parser.add_argument("--priority", action="store_true", help="vLLM with priority scheduling")
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--engine-label", required=True, help="engine version and launch settings")
    parser.add_argument("--repeat", type=int, default=1,
                        help="measurement windows to run back to back; report the spread")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.limit <= 200 or not 0 <= args.bulk <= 32 or args.interval <= 0 or args.max_new_tokens < 1:
        parser.error("invalid workload dimensions")
    if not 1 <= args.repeat <= 10:
        parser.error("--repeat must be between 1 and 10")
    if args.priority and args.backend != "vllm":
        parser.error("the request priority mapping is currently defined for vLLM")
    import sys

    build_dir = args.think_small.resolve() / "build"
    if not (build_dir / "evaluate.py").is_file():
        parser.error(f"--think-small must point at a clone of llm-think-small; {build_dir} has no evaluate.py")
    sys.path.insert(0, str(build_dir))
    from transformers import AutoTokenizer
    from evaluate import needs_special_tokens, score_row, select_rows
    from reason_data import read_jsonl
    from reasoning_format import SYSTEM_PROMPT

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    rows = select_rows(read_jsonl(args.data), args.limit, 13)
    if len(rows) != args.limit:
        parser.error("fewer rows than requested")

    def render(question):
        text = tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        return tokenizer.encode(text, add_special_tokens=needs_special_tokens(tokenizer, [text]))

    prompts = [render(row["question"]) for row in rows]
    base_url = args.url.rstrip("/")

    def interactive(arrival, prompt):
        return completion(base_url, args.model, prompt, args.max_new_tokens, arrival,
                          "interactive", 0 if args.priority else None)

    bulk_body = " ".join(["The ledger contains a recurring fixed fee."] * 128)
    bulk_prompt = render(f"{bulk_body} List these charges in detail.")

    def measure():
        """One warmup, then one saturated measurement window."""
        completion(base_url, args.model, prompts[0], min(args.max_new_tokens, 16),
                   time.monotonic(), "warmup", 0 if args.priority else None)
        metrics_before = metric_snapshot(base_url)
        stop = Event()

        def bulk_worker(worker):
            result = []
            while not stop.is_set():
                prompt = bulk_prompt
                if args.unique_bulk_prefixes:
                    prompt = render(f"Ledger {worker}-{len(result)}. {bulk_body} List these charges in detail.")
                item = completion(base_url, args.model, prompt, min(128, args.max_new_tokens),
                                  time.monotonic(), "bulk", 10 if args.priority else None)
                result.append((time.monotonic(), item["output_tokens"]))
            return result

        with ThreadPoolExecutor(max_workers=args.limit + args.bulk) as pool:
            background = [pool.submit(bulk_worker, worker) for worker in range(args.bulk)]
            start = time.monotonic() + (0.5 if args.bulk else 0.05)
            futures = [pool.submit(schedule, interactive, start + index * args.interval, prompt)
                       for index, prompt in enumerate(prompts)]
            try:
                results = [future.result() for future in futures]
            finally:
                stop.set()
            end = time.monotonic()
            bulk_results = [item for worker in background for item in worker.result()]
        duration = end - start
        steady_bulk = [tokens for end_at, tokens in bulk_results if start <= end_at <= end]
        for row, result in zip(rows, results, strict=True):
            result["score"] = score_row(row, result["text"])
        in_slo = [item for item in results if item["ttft_seconds"] <= 1
                  and item["tpot_seconds"] is not None and item["tpot_seconds"] <= 0.05]
        tpots = [item["tpot_seconds"] for item in results if item["tpot_seconds"] is not None]
        return dict(
            n=len(results), duration_seconds=duration,
            strict_success=sum(item["score"]["strict_correct"] for item in results),
            ttft=latency_summary([item["ttft_seconds"] for item in results]),
            tpot=latency_summary(tpots) if tpots else None,
            median_dispatch_ms=median(item["dispatch_seconds"] for item in results) * 1000,
            interactive_goodput_per_min=len(in_slo) * 60 / duration,
            bulk_completed_including_drain=len(bulk_results),
            bulk_completed_during_measurement=len(steady_bulk),
            bulk_completion_tokens_per_second=sum(steady_bulk) / duration,
            metrics_before=metrics_before, metrics_after=metric_snapshot(base_url), items=results,
        )

    runs = [measure() for _ in range(args.repeat)]
    spread = None
    if len(runs) > 1:
        spread = {key: [round(run[key], 3) for run in runs] for key in
                  ("strict_success", "interactive_goodput_per_min")}
        spread["ttft_p95_ms"] = [round(run["ttft"]["p95_ms"], 1) for run in runs]
    report = dict(
        backend=args.backend, engine=args.engine_label, timestamp=datetime.now(timezone.utc).isoformat(),
        input_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
        prompt_tokens_sha256=hashlib.sha256(json.dumps(prompts).encode()).hexdigest(),
        workload=dict(interactive_arrival_seconds=args.interval, bulk_workers=args.bulk,
                      max_new_tokens=args.max_new_tokens, priority=args.priority,
                      unique_bulk_prefixes=args.unique_bulk_prefixes, repeats=args.repeat),
        **runs[0], repeats=len(runs), run_spread=spread,
    )
    if len(runs) > 1:
        report["runs"] = [{key: value for key, value in run.items() if key != "items"} for run in runs]
    deterministic = {run["strict_success"] for run in runs}
    if len(deterministic) > 1:
        print(f"warning: strict success differed across repeats: {sorted(deterministic)}", file=sys.stderr)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2)+"\n")
    temp.replace(args.out)


if __name__ == "__main__":
    main()

"""Measure greedy Transformers generation with the unchanged Think Small scorer."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time


class TokenClock:
    """Transformers invokes put once for the prompt and once per decode step."""
    def __init__(self):
        self.times = []
        self.prompt_seen = False

    def put(self, _tokens):
        if self.prompt_seen:
            self.times.append(time.perf_counter())
        self.prompt_seen = True

    def end(self):
        pass


def latency_summary(values):
    ordered = sorted(values)
    return {"p50_ms": statistics.median(ordered) * 1000,
            "p95_ms": ordered[((len(ordered) * 95 + 99) // 100) - 1] * 1000}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--think-small", type=Path, default=Path("../llm-think-small"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prefix-probe", action="store_true",
                        help="Compare cold, reused-prefix and early-token cache-miss generation")
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    args = parser.parse_args()
    if min(args.limit, args.max_new_tokens) < 1:
        parser.error("positive limit and token budget required")
    import torch
    import transformers

    sys.path.insert(0, str(args.think_small.resolve() / "build"))
    from evaluate import needs_special_tokens, score_row, select_rows
    from reason_data import read_jsonl
    from reasoning_format import SYSTEM_PROMPT

    if not torch.cuda.is_available():
        parser.error("CUDA device required")
    rows = select_rows(read_jsonl(args.data), args.limit, args.seed)
    if len(rows) != args.limit:
        parser.error("fewer rows than requested")
    tokenizer = transformers.AutoTokenizer.from_pretrained(args.model)
    model = transformers.AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda"
    ).eval()

    def encode(row, preamble=SYSTEM_PROMPT):
        messages = [{"role": "system", "content": preamble},
                    {"role": "user", "content": row["question"]}]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        return tokenizer(prompt, return_tensors="pt",
                           add_special_tokens=needs_special_tokens(tokenizer, [prompt])).to("cuda")
    def run(row, inputs=None, cache=None):
        if inputs is None:
            inputs = encode(row)
        clock = TokenClock()
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            result = model.generate(**inputs, do_sample=False, num_beams=1, streamer=clock,
                                    max_new_tokens=args.max_new_tokens, past_key_values=cache)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        tokens = result[0, inputs["input_ids"].shape[1]:].tolist()
        if not tokens or len(tokens) != len(clock.times):
            raise RuntimeError("streamed tokens did not match the generated sequence")
        return score_row(row, tokenizer.decode(tokens, skip_special_tokens=True)) | {
            "output_tokens": tokens, "prompt_tokens": inputs["input_ids"].shape[1],
            "seconds": elapsed, "ttft_seconds": clock.times[0] - start,
            "tpot_seconds": (clock.times[-1] - clock.times[0]) / (len(tokens) - 1)
            if len(tokens) > 1 else None,
        }

    run(rows[0])
    torch.cuda.reset_peak_memory_stats()
    items = []
    probes = []
    if args.prefix_probe:
        original = [encode(row) for row in rows]
        first = original[0]["input_ids"][0]
        shared = min(
            [first.numel() - 1]
            + [next((index for index, (a, b) in enumerate(zip(first.tolist(), item["input_ids"][0].tolist()))
                     if a != b), min(first.numel(), item["input_ids"].shape[1]) - 1)
               for item in original]
        )
        if shared < 1:
            parser.error("no common prefix to reuse")
        prefix = first[:shared].unsqueeze(0)
        with torch.inference_mode():
            template = model(input_ids=prefix, use_cache=True, logits_to_keep=1).past_key_values
    for index, row in enumerate(rows):
        item = run(row)
        items.append(item)
        if args.prefix_probe:
            warm = run(row, original[index], deepcopy(template))
            changed = encode(row, preamble="Overview. " + SYSTEM_PROMPT)
            matches = torch.equal(changed["input_ids"][:, :shared], prefix)
            if matches:
                raise RuntimeError("the early preamble mutation matched the original prefix")
            cold_miss = run(row, changed)
            probes.append({"shared_tokens": shared, "cold_ttft_ms": item["ttft_seconds"] * 1000,
                           "warm_ttft_ms": warm["ttft_seconds"] * 1000,
                           "changed_ttft_ms": cold_miss["ttft_seconds"] * 1000,
                           "cache_hit_for_changed": matches,
                           "same_output_tokens": warm["output_tokens"] == item["output_tokens"]})
        print(f"Measured {len(items)}/{len(rows)}", flush=True)
    tpot = [item["tpot_seconds"] for item in items if item["tpot_seconds"] is not None]
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
    ).strip().splitlines()
    result = {
        "experiment": "serial_transformers_baseline",
        "flags": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "stack": {"device": torch.cuda.get_device_name(), "torch": torch.__version__,
                  "transformers": transformers.__version__, "cuda": torch.version.cuda, "drivers": driver},
        "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "scorer_commit": subprocess.check_output(
            ["git", "-C", str(args.think_small), "rev-parse", "HEAD"], text=True
        ).strip(),
        "n": len(items), "strict_success": sum(item["strict_correct"] for item in items),
        "ttft": latency_summary([item["ttft_seconds"] for item in items]),
        "tpot": latency_summary(tpot) if tpot else None,
        "generated_tokens_per_second": sum(len(item["output_tokens"]) for item in items)
        / sum(item["seconds"] for item in items),
        "peak_vram_allocated": torch.cuda.max_memory_allocated(),
        "peak_vram_reserved": torch.cuda.max_memory_reserved(),
        "items": items,
        "prefix_probes": probes,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(args.out)


if __name__ == "__main__":
    main()

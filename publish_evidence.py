"""Stage validated HTTP benchmark evidence in the static Space directory."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--dest", type=Path, default=Path("spaces/serve-fast"))
    args = parser.parse_args()
    index = []
    artifacts = {}
    by_configuration = {}
    for path in args.runs:
        run = json.loads(path.read_text())
        if run["backend"] not in {"vllm", "sglang"} or run["n"] != len(run["items"]):
            parser.error(f"invalid engine evidence in {path}")
        workload = run["workload"]
        filename = f"engine-{path.stem}.json"
        if filename in artifacts:
            parser.error(f"duplicate run name {path.stem}")
        artifacts[filename] = run
        key = (run["engine"], run["prompt_tokens_sha256"], workload["max_new_tokens"],
               workload["interactive_arrival_seconds"], workload["priority"])
        by_configuration.setdefault(key, []).append((path.stem, run))
        entry = {key: run[key] for key in ("n", "ttft", "tpot", "strict_success", "interactive_goodput_per_min",
                                            "bulk_completion_tokens_per_second")}
        index.append(entry | {"label": path.stem, "file": filename, "engine": run["engine"],
                              "bulk_workers": workload["bulk_workers"],
                              "max_new_tokens": workload["max_new_tokens"]})
    comparisons = []
    for group in by_configuration.values():
        idle = next(((name, run) for name, run in group if not run["workload"]["bulk_workers"]), None)
        if idle is None:
            continue
        idle_name, reference = idle
        for mixed_name, run in group:
            if not run["workload"]["bulk_workers"]:
                continue
            pairs = list(zip(reference["items"], run["items"], strict=True))
            comparisons.append({"reference": idle_name, "mixed": mixed_name, "n": len(pairs),
                                "same_text": sum(a["text"] == b["text"] for a, b in pairs),
                                "score_flips": sum(a["score"]["strict_correct"] != b["score"]["strict_correct"]
                                                   for a, b in pairs)})
    args.dest.mkdir(parents=True, exist_ok=True)
    for name, content in artifacts.items():
        (args.dest / name).write_text(json.dumps(content, indent=2) + "\n")
    (args.dest / "engine-runs.json").write_text(json.dumps(index, indent=2) + "\n")
    (args.dest / "engine-comparisons.json").write_text(json.dumps(comparisons, indent=2) + "\n")


if __name__ == "__main__":
    main()

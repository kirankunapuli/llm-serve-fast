"""Deterministic queue and prefix-cache simulations, with explicit assumed costs."""
import argparse
from collections import OrderedDict, deque
from dataclasses import dataclass
import json
from pathlib import Path


@dataclass
class Request:
    arrival: int
    prefill: int
    remaining: int
    first_token: int | None = None


def replay(policy, horizon=8000, slots=4):
    """Advance a simulated clock in milliseconds under permanent bulk saturation."""
    arrivals = deque(Request(at, 48, 32) for at in range(10, horizon, 251))
    waiting = deque()
    active = []
    ready = []
    bulk_tokens = elapsed = 0
    while elapsed < horizon or arrivals or waiting or any(interactive for interactive, _ in active):
        while arrivals and arrivals[0].arrival <= elapsed:
            waiting.append(arrivals.popleft())
        if waiting and policy in {"priority", "chunked"}:
            while len(active) >= slots and any(not interactive for interactive, _ in active):
                index = next(i for i, (interactive, _) in enumerate(active) if not interactive)
                active.pop(index)
        while len(active) < slots:
            if waiting:
                active.append((True, waiting.popleft()))
            elif elapsed < horizon and (policy != "reserved" or len(active) < slots - 1):
                active.append((False, Request(elapsed, 120, 48)))
            else:
                break
        if not active:
            elapsed = arrivals[0].arrival if arrivals else horizon
            continue
        for _, request in active:
            chunk = min(request.prefill, 12) if policy == "chunked" else request.prefill
            request.prefill -= chunk
            elapsed += chunk
        decoding = [(interactive, request) for interactive, request in active if not request.prefill]
        if decoding:
            elapsed += 5 + len(decoding)
        for interactive, request in decoding:
            if request.first_token is None:
                request.first_token = elapsed
            request.remaining -= 1
            if not interactive and elapsed <= horizon:
                bulk_tokens += 1
            if not request.remaining and interactive:
                ttft = request.first_token - request.arrival
                tpot = (elapsed - request.first_token) / 31
                ready.append({"arrival_ms": request.arrival, "first_token_ms": request.first_token,
                              "complete_ms": elapsed, "ttft_ms": ttft, "tpot_ms": tpot,
                              "in_slo": ttft <= 1000 and tpot <= 50})
        active = [(interactive, request) for interactive, request in active if request.remaining]
    ordered = sorted(row["ttft_ms"] for row in ready)
    return {"interactive": ready, "goodput_per_min": sum(row["in_slo"] for row in ready) * 60000 / horizon,
            "p95_ttft_ms": ordered[((len(ordered) * 95 + 99) // 100) - 1],
            "bulk_tokens_per_second": bulk_tokens * 1000 / horizon}


class LRUCache:
    """Ordered-dict cache where every access refreshes recency and eviction takes the oldest."""

    def __init__(self, capacity, pinned=()):
        if capacity < 1 or len(set(pinned)) >= capacity:
            raise ValueError("the cache requires a slot for each admitted traffic class")
        self.capacity = capacity
        self.pinned = frozenset(pinned)
        self.entries = OrderedDict()
        self.hits = self.evictions = 0

    def get(self, key):
        if key not in self.entries:
            return False
        self.entries.move_to_end(key)
        self.hits += 1
        return True

    def put(self, key):
        self.entries[key] = None
        self.entries.move_to_end(key)
        self._trim()

    def _trim(self):
        while len(self.entries) > self.capacity:
            victim = next((key for key in self.entries if key not in self.pinned), None)
            if victim is None:
                return
            del self.entries[victim]
            self.evictions += 1


def cache_trace(protect, bulk_prefixes, capacity=128):
    """Share one reusable preamble block with unique bulk blocks under a bounded budget."""
    cache = LRUCache(capacity, pinned=("preamble",) if protect else ())
    cache.entries["preamble"] = None
    for index in range(bulk_prefixes):
        if index % 256 == 255:
            cache.get("preamble")
            cache.put("preamble")
        cache.put(index)
    return {"hits": cache.hits, "probes": bulk_prefixes // 256,
            "evictions": cache.evictions, "capacity": capacity}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    output = {
        "source": "discrete_event_simulation",
        "assumptions": {"horizon_ms": 8000, "slots": 4, "interactive_prefill_ms": 48,
                        "bulk_prefill_ms": 120, "chunk_ms": 12, "bulk_prefixes": 100000},
        "policies": {name: replay(name) for name in ("fifo", "priority", "reserved", "chunked")},
        "cache": {"lru": cache_trace(False, 100_000), "reserved": cache_trace(True, 100_000)},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()

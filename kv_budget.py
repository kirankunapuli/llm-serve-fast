"""Calculate KV storage from a model's text configuration."""
import argparse
import json
from pathlib import Path


def budget(config, context, dtype_bytes, block_size, available_bytes):
    config = config.get("text_config", config)
    layers = config.get("layer_types") or ["full_attention"] * config["num_hidden_layers"]
    shared_layers = config.get("num_kv_shared_layers", 0)
    if shared_layers:
        layers = layers[:-shared_layers]
    head_dim = config.get("head_dim") or config["hidden_size"] // config["num_attention_heads"]
    default_heads = config.get("num_key_value_heads") or config["num_attention_heads"]
    blocks = (context + block_size - 1) // block_size
    per_sequence = 0
    for layer in layers:
        sliding = layer == "sliding_attention"
        heads = default_heads if sliding else config.get("num_global_key_value_heads") or default_heads
        dim = head_dim if sliding else config.get("global_head_dim") or head_dim
        retained = min(context, config.get("sliding_window") or context) if sliding else context
        padded = (retained + block_size - 1) // block_size * block_size
        per_sequence += 2 * heads * dim * dtype_bytes * padded
    return dict(context_tokens=context, dtype_bytes=dtype_bytes, block_size=block_size,
                context_blocks=blocks, kv_bytes_per_sequence=per_sequence,
                available_bytes=available_bytes, concurrent_sequences=available_bytes // per_sequence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--dtype-bytes", type=int, default=2)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--card-gib", type=float, default=24)
    parser.add_argument("--reserved-gib", type=float, required=True, help="Weights and runtime overhead")
    args = parser.parse_args()
    if min(args.context, args.dtype_bytes, args.block_size) < 1 or not 0 <= args.reserved_gib < args.card_gib:
        parser.error("positive dimensions and available memory are required")
    result = budget(json.loads(args.config.read_text()), args.context, args.dtype_bytes,
                    args.block_size, int((args.card_gib - args.reserved_gib) * 2**30))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

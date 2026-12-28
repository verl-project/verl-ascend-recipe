# SPDX-License-Identifier: Apache-2.0
"""BF16 actor state, attention tensor sizes and single-sequence rollout cache."""

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from math import ceil
from pathlib import Path

GIB = 2**30
M = 2**20


@dataclass(frozen=True)
class Profile:
    name: str
    attention: str
    context: int
    hidden: int
    layers: int
    heads: int
    kv_heads: int
    dim: int
    params: int
    experts: int = 0
    routed: int = 0
    embedding: int = 0  # separately row-sharded table included in params
    linear: int = 0
    key_heads: int = 0
    value_heads: int = 0
    window_layers: int = 0
    window: int = 0
    latent: int = 0  # compressed KV including shared RoPE channels
    value_dim: int = 0
    indexers: int = 0
    topk: int = 0
    ratio: int = 1
    streams: int = 1
    index_heads: int = 32


def moe(layers, experts, hidden, mid):
    return 3 * layers * experts * hidden * mid


def v3_parameters(sparse):
    # Main projection matrices only. Skip MTP, norms and router biases.
    h = 7168
    mla = h * (1536 + 576) + 1536 * 128 * 192 + 512 * 128 * 256 + h * 128 * 128
    index = 1536 * 64 * 128 + h * (128 + 64) if sparse else 0
    return 2 * h * 129280 + 61 * (mla + index) + moe(3, 1, h, 18432) + moe(58, 257, h, 2048) + 58 * h * 256


# Parameter counts with a B/T suffix in the model cards are rounded.
KIMI = {
    "context": M,
    "hidden": 7168,
    "layers": 93,
    "heads": 96,
    "kv_heads": 1,
    "dim": 192,
    "params": 2800_000_000_000,
    "experts": 896,
    "routed": moe(92, 896, 3584, 3072),
    "linear": 69,
    "key_heads": 96,
    "value_heads": 96,
    "latent": 576,
    "value_dim": 128,
}
SHARED = {
    "context": M,
    "hidden": 6144,
    "layers": 78,
    "heads": 64,
    "kv_heads": 1,
    "dim": 256,
    "experts": 256,
    "latent": 576,
    "value_dim": 256,
    "indexers": 21,
    "topk": 2048,
}
V3 = {
    "context": 163840,
    "hidden": 7168,
    "layers": 61,
    "heads": 128,
    "kv_heads": 1,
    "dim": 192,
    "experts": 256,
    "routed": moe(58, 256, 7168, 2048),
    "latent": 576,
    "value_dim": 128,
}
PROFILES = (
    Profile(
        "Qwen4-35B-A3B",
        "GDN+QSA",
        M,
        2048,
        40,
        16,
        2,
        256,
        55_000_000_000,
        256,
        moe(40, 256, 2048, 512),
        embedding=20_000_000_000,
        linear=30,
        key_heads=16,
        value_heads=32,
        indexers=10,
        topk=2048,
        ratio=4,
        streams=4,
        index_heads=4,
    ),
    Profile("Kimi-K3", "KDA+Gated MLA", **KIMI),
    Profile("Kimi-K3.1-Pro", "KDA+Gated DSA", **KIMI, indexers=24, topk=2048),
    Profile(
        "Hy4",
        "Gated DSA+IndexCache",
        **SHARED,
        params=770_000_000_000,
        routed=moe(77, 256, 6144, 2048),
        streams=4,
    ),
    Profile("GLM-5.3", "DSA+IndexCache", **SHARED, params=743377019904, routed=moe(75, 256, 6144, 2048)),
    Profile("GLM-5.2", "DSA+IndexCache", **SHARED, params=743377019904, routed=moe(75, 256, 6144, 2048)),
    Profile("GLM-4.5-Air", "GQA", 131072, 4096, 46, 96, 8, 128, 110468877832, 128, 101871255552),
    Profile(
        "Qwen3.6-35B-A3B",
        "GDN+GQA",
        262144,
        2048,
        40,
        16,
        2,
        256,
        34660610688,
        256,
        32212254720,
        linear=30,
        key_heads=16,
        value_heads=32,
    ),
    Profile(
        "Qwen3.8-27B",
        "GDN+GQA",
        262144,
        5120,
        64,
        24,
        4,
        256,
        26895998464,
        linear=48,
        key_heads=16,
        value_heads=48,
    ),
    Profile(
        "DeepSeek-V4.1-Flash",
        "SWA+shared compressed KV",
        M,
        5120,
        40,
        64,
        1,
        512,
        748494654064,
        384,
        543581798400,
        embedding=196613849600,
        window=128,
        indexers=8,
        topk=512,
        streams=4,
    ),
    Profile("DeepSeek-V3", "MLA", **V3, params=v3_parameters(False)),
    Profile(
        "DeepSeek-V3.2",
        "DSA",
        **V3,
        params=v3_parameters(True),
        index_heads=64,
        indexers=61,
        topk=2048,
    ),
    Profile("Llama-3.1-8B", "GQA", 131072, 4096, 32, 32, 8, 128, 8030261248),
    Profile(
        "OLMo-3-7B",
        "SWA+MHA",
        65536,
        4096,
        32,
        32,
        32,
        128,
        7298011136,
        window_layers=24,
        window=4096,
    ),
    Profile("Falcon-7B", "MQA", 2048, 4544, 32, 71, 1, 64, 7_000_000_000),
)


def causal(tokens, limit):
    """Causal key visits per query head, summed over all positions."""
    n = min(tokens, limit)
    return n * (n + 1) // 2 + (tokens - n) * n


def attention(p, t, tile, cp):
    full = p.layers - p.linear - p.window_layers
    # FP32 delta state, plus the last three BF16 inputs of a width-4 conv.
    state = 4 * p.value_heads * 128**2
    conv = 2 * 3 * (2 * p.key_heads + p.value_heads) * 128
    recurrent = p.linear * (state + conv)
    width = p.latent or 2 * p.kv_heads * p.dim
    kv = 2 * width * (full * t + p.window_layers * min(t, p.window))
    index = 2 * 128 * p.indexers * (t // p.ratio)
    # QSA selects 2048 tokens from complete blocks plus the unfinished block.
    bound = p.topk + p.ratio - 1 if p.topk else t
    visits = full * causal(t, bound) + p.window_layers * causal(t, p.window)
    scan = p.indexers * (t // p.ratio)
    selected = min(t, bound)
    qkv = p.heads * (p.dim + (p.value_dim or p.dim)) + width
    if p.linear:
        qkv = max(qkv, 2 * (p.key_heads + p.value_heads) * 128)
    if p.name == "DeepSeek-V4.1-Flash":
        # 40 tied K=V windows, 3 half-rate and 1 full-rate KV producers.
        kv = 2 * 512 * (40 * min(t, 128) + 3 * (t // 2) + t)
        scan = 3 * (t // 2) + 5 * t
        index = 2 * 128 * scan
        visits = 40 * causal(t, 128) + 20 * causal(t, 512)
        visits += 18 * (causal(t // 2, 512) + causal((t - 1) // 2, 512))
        selected = min(t, 128) + min(t, 512)
        qkv = 2 * p.heads * p.dim + p.dim
    # Recompute one layer at a time, keeping that layer's local K/V history.
    # A delta layer instead saves the recurrent matrix at each chunk boundary.
    history = 2 * width * ceil(t / cp)
    if p.name == "DeepSeek-V4.1-Flash":
        history = 2 * 512 * (ceil(t / cp) + 128)
    boundaries = ceil(ceil(t / cp) / tile) * state
    return {
        "layer_history_MiB": history / 2**20,
        "delta_boundaries_MiB": boundaries / 2**20,
        "kv_GiB": kv / GIB,
        "index_GiB": index / GIB,
        "recurrent_GiB": recurrent / GIB,
        "rollout_GiB": (kv + index + recurrent) / GIB,
        "qk_pairs_T_upper": visits * p.heads / 1e12,
        "index_keys_per_last_query_upper": scan,
        # Counterfactual materialized logits versus an online tiled kernel.
        "dense_logits_GiB": 2 * p.heads * ceil(t / cp) * t / GIB,
        "selected_logits_tile_MiB": 2 * p.heads * tile * selected / 2**20,
        "online_score_tile_MiB": 4 * p.heads * tile * min(selected, tile) / 2**20,
        "index_query_tile_MiB": 2 * p.index_heads * 128 * tile / 2**20 if p.indexers else 0,
        "qkv_output_tile_MiB": 2 * tile * qkv / 2**20,
        "topk_int32_tile_MiB": 4 * tile * min(p.topk, t) / 2**20,
        "recurrent_boundary_MiB": state / 2**20,
    }


def estimate(p, tokens, world=128, cp=1, chunk=512):
    if min(tokens, world, cp, chunk) < 1 or world % cp:
        raise ValueError("Positive sizes required and CP must divide world size")
    if p.routed + p.embedding > p.params or p.layers < p.linear + p.window_layers:
        raise ValueError("Invalid parameter or layer count")
    local = ceil(tokens / cp)
    tile = min(chunk, local)
    dense = p.params - p.routed - p.embedding
    # Whole experts, same rank assignment each layer. CPU optimizer shards dense states.
    per_rank = dense + ceil(p.embedding / world)
    if p.experts:
        per_rank += ceil(p.experts / world) * (p.routed // p.experts)
    actor = 4 * per_rank / GIB
    if p.name == "DeepSeek-V4.1-Flash" and world == 128:
        # EP128 checkpoint inventory, including FP32 tensors, plus matching gradients.
        actor = 2 * 28_242_217_408 / GIB
    residual = 2 * local * p.hidden * p.streams
    return dict(
        model=p.name,
        attention=p.attention,
        tokens=tokens,
        extrapolated=tokens > p.context,
        world=world,
        cp=cp,
        tile=tile,
        params_B=p.params / 1e9,
        ep_actor_GiB=actor,
        routed_only_floor_GiB=4 * p.routed / world / GIB,
        fully_sharded_actor_GiB=4 * p.params / world / GIB,
        cpu_adam_avg_GiB_per_rank=12 * p.params / world / GIB,
        residual_GiB=residual / GIB,
        all_layer_inputs_GiB=p.layers * residual / GIB,
        ppo_vectors_MiB=16 * local / 2**20,
        **attention(p, tokens, tile, cp),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", nargs="+", type=int, default=[262144, 524288, M])
    parser.add_argument("--model", nargs="+", choices=[p.name for p in PROFILES])
    parser.add_argument("--world", type=int, default=128)
    parser.add_argument("--cp", type=int, default=1)
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--html", type=Path, help="Write the default 128-rank sweep instead of CSV")
    args = parser.parse_args()
    if args.html:
        if len(sys.argv) != 3:
            parser.error("Use --html PATH alone for the default sweep")
        template = Path(__file__).with_name("report.template.html").read_text(encoding="utf-8")
        rows = [estimate(p, t, cp=cp) for p in PROFILES for t in (M // 4, M // 2, M) for cp in (1, 8, 16, 128)]
        with args.html.open("x", encoding="utf-8") as out:
            out.write(template.replace("/*DATA*/[]", json.dumps(rows)))
        return
    writer = None
    for p in PROFILES:
        if args.model and p.name not in args.model:
            continue
        for t in args.tokens:
            row = estimate(p, t, args.world, args.cp, args.chunk)
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow({k: round(v, 7) if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
    main()

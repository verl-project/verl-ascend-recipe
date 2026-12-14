"""Sample named checkpoint-format weights at export and before rollout load."""

import re
import socket
from hashlib import sha256

import torch
from hy4_top64_rl_gate import save_json

VIT_NAMES = {
    "vit.embeddings.patch_embedding.weight",
    "vit.embeddings.position_embedding.weight",
    "vit.layers.0.self_attn.q_proj.weight",
    "vit.perceive.proj.0.weight",
}
LANGUAGE_NAMES = {"model.embed_tokens.weight", "lm_head.weight"}
SELECTED_LAYERS = {0, 1, 37, 40, 41, 76, 77}
TARGET = re.compile(
    r"model\.layers\.(\d+)\.(self_attn\.(learnable_sink_param|q_a_proj\.weight|kv_a_proj_with_mqa\.weight)|mlp\.gate\.(weight|e_score_correction_bias))"
)


def selected(name):
    if name in VIT_NAMES or name in LANGUAGE_NAMES:
        return True
    match = TARGET.fullmatch(name)
    return match is not None and int(match[1]) in SELECTED_LAYERS


def describe(value):
    value = value.detach()
    if value.ndim and value.numel() > 129:
        positions = [(value.numel() - 1) * index // 16 for index in range(17)]
        axes = []
        for size in reversed(value.shape):
            axes.append(torch.tensor([position % size for position in positions], device=value.device))
            positions = [position // size for position in positions]
        sample = value[tuple(reversed(axes))].cpu()
    else:
        sample = value.reshape(-1).cpu()
    raw = memoryview(sample.contiguous().view(torch.uint8).numpy())
    return {
        "shape": list(value.shape),
        "stride": list(value.stride()),
        "dtype": str(value.dtype),
        "sample_count": sample.numel(),
        "sample_sha256": sha256(raw).hexdigest(),
    }


def witness_export_stream(weights, version, root):
    rows = {}
    count = 0
    rank = torch.distributed.get_rank()
    for name, weight in weights:
        if selected(name):
            if name in rows:
                raise ValueError(f"Duplicate export witness {name} in version {version}")
            rows[name] = describe(weight)
        count += 1
        yield name, weight
    save_json(
        root / f"export-rank{rank:02}.json", {"version": version, "rank": rank, "tensors": count, "samples": rows}
    )


class ReceiverWitness:
    def __init__(self, version, root, rank):
        self.version = version
        self.root = root
        self.rank = rank
        self.samples = {}
        self.count = 0
        self.bucket = 0

    def record(self, weights):
        self.bucket += 1
        self.count += len(weights)
        for name, weight in weights:
            if selected(name):
                if name in self.samples:
                    raise ValueError(f"Duplicate received witness {name} in version {self.version}")
                self.samples[name] = {**describe(weight), "bucket": self.bucket}

    def save(self):
        from vllm.distributed import get_dp_group

        dp_rank = get_dp_group().rank_in_group
        host = socket.gethostname().split(".")[0]
        target = self.root / f"received-{host}-dp{dp_rank}-tp{self.rank}.json"
        save_json(
            target,
            {
                "version": self.version,
                "rank": self.rank,
                "tensors": self.count,
                "buckets": self.bucket,
                "samples": self.samples,
            },
        )

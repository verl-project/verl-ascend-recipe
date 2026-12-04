"""Per-layer expert counts for pruned DeepSeek checkpoints."""

import copy


def layer_expert_config(config, layer_idx):
    counts = getattr(config, "num_experts_per_layer", None)
    if counts is None:
        return config
    if len(counts) != config.num_hidden_layers or any(
        not isinstance(n, int) or isinstance(n, bool) or n < config.num_experts_per_tok for n in counts
    ):
        raise ValueError("Invalid num_experts_per_layer: expected one count >= top-k per model layer")
    if not 0 <= layer_idx < len(counts):
        raise ValueError("Per-layer expert counts do not cover this layer (MTP must be disabled)")
    local = copy.copy(config)
    local.n_routed_experts = counts[layer_idx]
    local.num_local_experts = counts[layer_idx]
    return local

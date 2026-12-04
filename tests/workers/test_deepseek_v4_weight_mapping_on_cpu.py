# Copyright 2026 The verl contributors
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

import pytest
import torch

from verl.experimental.deepseek_v4_batch_invariant.weight_mapping import serving_name, serving_weights


@pytest.mark.parametrize(
    ("training", "serving"),
    [
        ("model.hc_head.hc_fn", "model.hc_head_fn"),
        ("model.hc_head.hc_base", "model.hc_head_base"),
        ("model.layers.2.attn_hc.scale", "model.layers.2.hc_attn_scale"),
        ("model.layers.2.ffn_hc.fn", "model.layers.2.hc_ffn_fn"),
        ("model.layers.2.self_attn.sinks", "model.layers.2.self_attn.attn_sink"),
        ("model.layers.2.self_attn.q_a_norm.weight", "model.layers.2.self_attn.q_norm.weight"),
        ("model.layers.2.self_attn.o_a_proj.weight", "model.layers.2.self_attn.wo_a.weight"),
        ("model.layers.2.self_attn.compressor.position_bias", "model.layers.2.self_attn.compressor.ape"),
        ("model.layers.2.self_attn.compressor.kv_proj.weight", "model.layers.2.self_attn.compressor.wkv.weight"),
        ("model.layers.2.self_attn.compressor.kv_norm.weight", "model.layers.2.self_attn.compressor.norm.weight"),
        ("model.layers.2.self_attn.compressor.indexer.q_b_proj.weight", "model.layers.2.self_attn.indexer.wq_b.weight"),
        (
            "model.layers.2.self_attn.compressor.indexer.position_bias",
            "model.layers.2.self_attn.indexer.compressor.ape",
        ),
        (
            "model.layers.2.self_attn.compressor.indexer.kv_proj.weight",
            "model.layers.2.self_attn.indexer.compressor.wkv.weight",
        ),
        (
            "model.layers.2.self_attn.compressor.indexer.gate_proj.weight",
            "model.layers.2.self_attn.indexer.compressor.wgate.weight",
        ),
        (
            "model.layers.2.self_attn.compressor.indexer.kv_norm.weight",
            "model.layers.2.self_attn.indexer.compressor.norm.weight",
        ),
        (
            "model.layers.2.self_attn.compressor.indexer.scorer.weights_proj.weight",
            "model.layers.2.self_attn.indexer.weights_proj.weight",
        ),
        ("model.layers.2.mlp.experts.123.gate_proj.weight", "model.layers.2.mlp.experts.123.gate_proj.weight"),
        ("model.layers.2.mlp.gate.tid2eid", "model.layers.2.mlp.gate.tid2eid"),
        ("lm_head.weight", "lm_head.weight"),
    ],
)
def test_transformers5_names_match_ascend_loader(training, serving):
    assert serving_name(training) == serving


def test_mapping_preserves_live_tensor_identity_and_control_precision():
    # Renaming must not BF16-round FP32 controls or copy a stale CPU snapshot.
    control = torch.tensor([1.00001], dtype=torch.float32)
    projection = torch.ones(3, 5, dtype=torch.bfloat16)
    source = iter([("model.hc_head.hc_scale", control), ("model.layers.0.self_attn.q_a_proj.weight", projection)])
    stream = serving_weights(source)
    control.add_(0.00002)
    name, tensor = next(stream)
    assert name == "model.hc_head_scale"
    assert tensor is control
    assert tensor.dtype == torch.float32
    name, tensor = next(stream)
    assert name == "model.layers.0.self_attn.wq_a.weight"
    assert tensor is projection
    assert tuple(tensor.shape) == (3, 5)

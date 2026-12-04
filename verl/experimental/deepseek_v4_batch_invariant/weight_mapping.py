# Copyright 2026 The verl contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Transformers 5 DeepSeek V4 export names to Ascend vLLM load names."""

import re


def serving_name(name):
    for phase in ("attn", "ffn"):
        name = re.sub(rf"\.{phase}_hc\.(fn|base|scale)$", rf".hc_{phase}_\1", name)
    name = re.sub(r"\.hc_head\.(hc_fn|hc_base|hc_scale)$", lambda m: ".hc_head_" + m[1][3:], name)
    prefix = ".self_attn.compressor.indexer."
    if prefix in name:
        base, leaf = name.split(prefix)
        if leaf.startswith("scorer.weights_proj."):
            leaf = leaf.removeprefix("scorer.")
        elif leaf.startswith(("kv_proj.", "gate_proj.", "kv_norm.")) or leaf == "position_bias":
            leaf = "compressor." + leaf
        name = base + ".self_attn.indexer." + leaf
    if ".self_attn." in name:
        for old, new in (
            ("q_a_proj", "wq_a"),
            ("q_b_proj", "wq_b"),
            ("kv_proj", "wkv"),
            ("o_a_proj", "wo_a"),
            ("o_b_proj", "wo_b"),
            ("gate_proj", "wgate"),
            ("q_a_norm", "q_norm"),
        ):
            name = name.replace("." + old + ".", "." + new + ".")
        name = name.replace(".compressor.kv_norm.", ".compressor.norm.")
        name = name.replace(".compressor.position_bias", ".compressor.ape")
        if name.endswith(".sinks"):
            name = name.removesuffix(".sinks") + ".attn_sink"
    return name


def serving_weights(weights):
    for name, tensor in weights:
        yield serving_name(name), tensor

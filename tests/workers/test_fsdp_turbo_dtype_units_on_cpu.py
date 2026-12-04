# Copyright 2026 Bytedance Ltd. and/or its affiliates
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

import pytest
import torch
from torch import nn

from verl.workers.engine.fsdp.fsdp_turbo_impl import dtype_homogeneous_fsdp_units


def test_units_preserve_fp32_controls_and_cover_each_parameter_once():
    model = nn.Module()
    model.block = nn.Module()
    model.block.control = nn.Parameter(torch.ones(4, dtype=torch.float32))
    model.block.projection = nn.Linear(4, 4, dtype=torch.bfloat16)
    model.block.norm = nn.LayerNorm(4, dtype=torch.float32)
    model.output = nn.Linear(4, 2, dtype=torch.bfloat16)
    original = {id(parameter): parameter.dtype for parameter in model.parameters()}
    claimed = set()
    for name in dtype_homogeneous_fsdp_units(model):
        owned = {
            id(parameter): parameter
            for parameter in model.get_submodule(name).parameters()
            if id(parameter) not in claimed
        }
        assert owned
        assert len({parameter.dtype for parameter in owned.values()}) == 1
        claimed.update(owned)
    assert claimed == set(original)
    assert {id(parameter): parameter.dtype for parameter in model.parameters()} == original


def test_rejects_mixed_parameters_owned_by_one_module():
    model = nn.Module()
    model.a = nn.Parameter(torch.ones(2, dtype=torch.float32))
    model.b = nn.Parameter(torch.ones(2, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="multiple dtypes"):
        dtype_homogeneous_fsdp_units(model)

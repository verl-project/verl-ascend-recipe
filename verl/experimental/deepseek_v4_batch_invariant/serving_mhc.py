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
import torch

from .mhc import post, pre


def pre_inference(x, *args):
    """Bound serving scratch memory without changing per-token reductions."""
    if x.ndim != 3 or x.shape[0] <= 128:
        return pre(x, *args)
    outputs = [pre(chunk, *args) for chunk in x.split(128)]
    return tuple(torch.cat([output[i] for output in outputs]) for i in range(3))


class CandidateWorker:
    def install_batch_invariance(self):
        model = self.model_runner.model
        for layer in model.model.layers:
            from vllm.model_executor.models.utils import PPMissingLayer

            if isinstance(layer, PPMissingLayer):
                continue

            def hc_pre(x, weight, scale, base, layer=layer):
                return pre_inference(
                    x, weight, scale, base, layer.hc_mult, layer.hc_sinkhorn_iters, layer.norm_eps, layer.hc_eps
                )

            layer.hc_pre = hc_pre
            layer.hc_post = post
        return dict(layers=len(model.model.layers), candidate="shared-mhc-001")

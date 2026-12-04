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
import asyncio
import hashlib

import torch

from .serving_token_compressor import TokenWorker


class OnlineWorker(TokenWorker):
    def setup_online_sync(self, metadata):
        from verl.checkpoint_engine.hccl_checkpoint_engine import HCCLCheckpointEngine, MasterMetadata

        self.sync_engine = HCCLCheckpointEngine(64 * 1024**2)
        self.sync_engine.prepare()
        self.sync_engine.init_process_group(1, 2, MasterMetadata(**metadata))
        return "receiver_ready"

    def receive_online_weights(self, version):
        # Ascend BF16 experts live in [E,H,2I]/[E,I,H]. Expose a strided
        # checkpoint-layout view so expert-aware loaders write into live storage.
        # Native post-load transpose restores the same contiguous storage.
        from vllm.model_executor.model_loader.utils import process_weights_after_loading
        from vllm_ascend.ops.fused_moe.routed_experts import AscendUnquantizedFusedMoEMethod

        model = self.model_runner.model
        expert_layers = []
        for layer in model.modules():
            if isinstance(getattr(layer, "quant_method", None), AscendUnquantizedFusedMoEMethod):
                for key in ("w13_weight", "w2_weight"):
                    p = getattr(layer, key)
                    assert p.ndim == 3 and p.is_contiguous(), (key, p.shape, p.stride())
                    p.data = p.data.transpose(1, 2)
                expert_layers.append(layer)
        assert len(expert_layers) == 4, len(expert_layers)

        async def receive():
            loaded = set()
            count = 0
            nbytes = 0
            async for name, tensor in self.sync_engine.receive_weights(version):
                loaded.update(model.load_weights([(name, tensor)]))
                count += 1
                nbytes += tensor.nbytes
                if count % 256 == 0:
                    print("SYNC_RECEIVED", version, count, name, flush=True)
            return loaded, count, nbytes

        loaded, count, nbytes = asyncio.run(receive())
        process_weights_after_loading(
            model, self.model_runner.model_config, torch.device("npu", torch.npu.current_device())
        )
        torch.npu.synchronize()
        head = model.model.hc_head_fn.detach().float().cpu().contiguous().numpy().tobytes()
        return dict(
            version=version,
            tensors=count,
            bytes=nbytes,
            loaded_parameters=len(loaded),
            hc_head_sha256=hashlib.sha256(head).hexdigest(),
        )

"""Native GRPO IPC weight receiver with explicit Ascend DeepSeek-V4 refit."""

from verl.workers.rollout.vllm_rollout.utils import vLLMColocateWorkerExtension

from .serving_token_compressor import TokenWorker


class GRPOWorker(vLLMColocateWorkerExtension, TokenWorker):
    def update_weights_from_ipc(self, peft_config=None, base_sync_done=False, use_shm=False):
        from vllm_ascend.ops.fused_moe.routed_experts import AscendUnquantizedFusedMoEMethod

        if peft_config is not None:
            raise ValueError("DeepSeek GRPO audit currently requires full model updates")
        for model in self._iter_all_models():
            for layer in model.modules():
                if isinstance(getattr(layer, "quant_method", None), AscendUnquantizedFusedMoEMethod):
                    for key in ("w13_weight", "w2_weight"):
                        weight = getattr(layer, key)
                        if weight.ndim != 3 or not weight.is_contiguous():
                            raise ValueError(f"Unexpected live Ascend expert layout for {key}")
                        weight.data = weight.data.transpose(1, 2)
        # The native receiver streams IPC buckets and performs native post-load
        # processing once, restoring expert layout and refreshing FP32 router copies.
        super().update_weights_from_ipc(peft_config, base_sync_done, use_shm)
        TokenWorker.install_batch_invariance(self)
        import os

        directory = os.environ.get("VERL_GRPO_DIFF0_DIR")
        if directory and not getattr(self, "_initial_sync_diagnosed", False):
            from .weight_diagnostics import record_initial_sync

            record_initial_sync(self, directory)
            self._initial_sync_diagnosed = True

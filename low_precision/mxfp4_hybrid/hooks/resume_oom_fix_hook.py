"""Fix 2x-3x NPU OOM in TransformerEngineNPU FusedAdam.load_state_dict during checkpoint resume.

Root cause:
  Megatron DistributedOptimizer.sharded_state_dict(is_loading=True) calls
  self.load_state_dict(self.state_dict()), and MegatronCheckpointManager.load_checkpoint()
  calls self.optimizer.load_state_dict(loaded_optim["optimizer"]).
  In TE-NPU FusedAdam.load_state_dict, line 271 clones every (exp_avg, exp_avg_sq, master_param)
  tensor onto NPU into `saved_state_tensors`, and then calls `super().load_state_dict(state_dict)`
  which allocates ANOTHER full NPU copy before `set_scaled_state` overwrites it.
  For Qwen3-30B-A3B on 96 GB Ascend 950DT (43 GB/rank optimizer state), 2x-3x NPU allocation
  peaks at >86.7 GiB and OOMs.

Fix (100% bit-exact):
  1. Reuse in-place NPU tensor when state_dict tensor is identical to current self.state tensor,
     otherwise stage saved_state_tensors on CPU (0 duplicate NPU memory).
  2. Strip exp_avg/exp_avg_sq/master_param from the shallow dict passed to super().load_state_dict
     so PyTorch base Optimizer.load_state_dict allocates 0 throwaway NPU tensors.
  3. Clear old self.state + torch.npu.empty_cache() before restoring via set_scaled_state.
"""

import ctypes
import functools
import gc
import importlib.abc
import importlib.machinery
import os
import sys
import threading
import time

_INSTALLED = False
_TLS = threading.local()


def _trim_host_ram() -> None:
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _patch_megatron_filesystem_async_streaming(mod):
    """Stream per-tensor sync D2H + periodic fdatasync/posix_fadvise(DONTNEED) during dist_ckpt save."""
    if os.environ.get("CKP_STREAMING_DIRECT", "1") != "1":
        return
    cls = getattr(mod, "FileSystemWriterAsync", None)
    if cls is None or getattr(cls, "_streaming_direct_patched", False):
        return
    import inspect
    import logging

    _write_item = mod._write_item
    _disable_gc = mod._disable_gc
    _process_memory = mod._process_memory
    flush_chunk_bytes = int(os.environ.get("DAPO_CKPT_FLUSH_CHUNK_MB", "128")) * 1024 * 1024

    def _evict_page_cache(stream, pos: int) -> None:
        try:
            stream.flush()
            fd = stream.fileno()
            os.fdatasync(fd)
            if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                os.posix_fadvise(fd, 0, pos, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass

    @staticmethod
    @_disable_gc()
    def _streaming_write_preloaded_data(
        transform_list,
        local_proc_idx: int,
        write_bucket,
        results_queue,
        count_queue,
        use_fsync: bool,
        **kwargs,
    ):
        import torch

        logger = logging.getLogger(__name__)
        use_msc = kwargs.get("use_msc", False)
        local_results = []
        try:
            file_name, storage_key, (bytes_data, tensor_data) = write_bucket
            extra_kwargs = {}
            if "serialization_format" in inspect.signature(_write_item).parameters:
                from torch.distributed.checkpoint.filesystem import SerializationFormat

                extra_kwargs["serialization_format"] = SerializationFormat.TORCH_SAVE
            if use_msc:
                import multistorageclient as msc

                open_file = msc.open
            else:
                open_file = open
            last_flush_pos = 0
            with open_file(file_name, "wb") as stream:
                for write_item, data in bytes_data:
                    local_results.append(
                        _write_item(*transform_list, stream, data, write_item, storage_key, **extra_kwargs)
                    )
                for write_item, tensor in tensor_data:
                    if tensor.is_cpu:
                        cpu_t = tensor
                        owns_cpu = False
                    else:
                        if hasattr(torch, "npu") and tensor.device.type == "npu":
                            torch.npu.set_device(tensor.device)
                        cpu_t = tensor.to("cpu", non_blocking=False)
                        owns_cpu = True
                    local_results.append(
                        _write_item(*transform_list, stream, cpu_t, write_item, storage_key, **extra_kwargs)
                    )
                    if owns_cpu:
                        del cpu_t
                    if not use_msc and flush_chunk_bytes > 0:
                        pos = stream.tell()
                        if pos - last_flush_pos >= flush_chunk_bytes:
                            _evict_page_cache(stream, pos)
                            last_flush_pos = pos
                if use_fsync:
                    if use_msc:
                        stream.fsync()
                    else:
                        stream.flush()
                        fd = stream.fileno()
                        os.fsync(fd)
                        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                            try:
                                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                            except OSError:
                                pass
            local_output = (local_proc_idx, local_results)
        except Exception as e:
            logger.debug(f"{local_proc_idx} failed: {e}")
            local_output = (local_proc_idx, e)
        if results_queue is not None:
            results_queue.put(local_output)
        if count_queue is not None:
            count_queue.get()
            count_queue.task_done()
        return local_output

    cls.write_preloaded_data = _streaming_write_preloaded_data
    cls._streaming_direct_patched = True


def _patch_verl_dist_checkpointing(mod):
    """Zero-staging pass-through + malloc_trim around dist_ckpt save when CKP_STREAMING_DIRECT=1."""
    if os.environ.get("CKP_STREAMING_DIRECT", "1") != "1":
        return
    fsa = sys.modules.get("megatron.core.dist_checkpointing.strategies.filesystem_async")
    if fsa is not None:
        _patch_megatron_filesystem_async_streaming(fsa)

    orig = getattr(mod, "_preload_tensors_for_sync_save", None)
    if orig is not None and not getattr(orig, "_streaming_direct_patched", False):
        import torch

        def _blocking_preload(write_buckets, non_blocking=False):
            fsa_mod = sys.modules.get("megatron.core.dist_checkpointing.strategies.filesystem_async")
            if fsa_mod is not None:
                _patch_megatron_filesystem_async_streaming(fsa_mod)
            if hasattr(torch, "npu") and torch.npu.is_available():
                torch.npu.synchronize()
            if fsa_mod is not None and getattr(
                getattr(fsa_mod, "FileSystemWriterAsync", None), "_streaming_direct_patched", False
            ):
                return write_buckets
            return orig(write_buckets, non_blocking=False)

        _blocking_preload._streaming_direct_patched = True
        mod._preload_tensors_for_sync_save = _blocking_preload

    orig_save_dist = getattr(mod, "save_dist_checkpointing", None)
    if orig_save_dist is not None and not getattr(orig_save_dist, "_streaming_direct_patched", False):
        import torch

        @functools.wraps(orig_save_dist)
        def _wrapped_save_dist(sharded_state_dict, ckpt_path, *args, **kwargs):
            t0 = time.monotonic()
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            _trim_host_ram()
            if hasattr(torch, "npu") and torch.npu.is_available():
                torch.npu.empty_cache()
            out = orig_save_dist(sharded_state_dict, ckpt_path, *args, **kwargs)
            _trim_host_ram()
            if hasattr(torch, "npu") and torch.npu.is_available():
                torch.npu.empty_cache()
            if rank == 0:
                print(
                    f"[CKP_DIRECT_STREAM] save_dist_checkpointing DONE "
                    f"path={ckpt_path} wall={time.monotonic() - t0:.1f}s",
                    flush=True,
                )
            return out

        _wrapped_save_dist._streaming_direct_patched = True
        mod.save_dist_checkpointing = _wrapped_save_dist
        mcm = sys.modules.get("verl.utils.checkpoint.megatron_checkpoint_manager")
        if mcm is not None:
            mcm.save_dist_checkpointing = _wrapped_save_dist


def _patch_megatron_deferred_opt(mod):
    """Defer Megatron optimizer NPU load until optimizer_step() for +45 GB backward HBM headroom."""
    cls = getattr(mod, "MegatronEngine", None)
    if cls is None or getattr(cls, "_deferred_opt_patched", False):
        return
    orig_to = getattr(cls, "to", None)
    orig_opt_step = getattr(cls, "optimizer_step", None)
    if orig_to is None or orig_opt_step is None:
        return

    @functools.wraps(orig_to)
    def wrapped_to(self, device: str, model: bool = True, optimizer: bool = True, grad: bool = True):
        if (
            device != "cpu"
            and optimizer
            and getattr(self, "_is_offload_optimizer", False)
            and getattr(self, "optimizer", None) is not None
        ):
            self._deferred_opt_load = True
            return orig_to(self, device, model=model, optimizer=False, grad=grad)
        if device == "cpu":
            self._deferred_opt_load = False
        return orig_to(self, device, model=model, optimizer=optimizer, grad=grad)

    @functools.wraps(orig_opt_step)
    def wrapped_opt_step(self):
        import torch

        from verl.utils.megatron_utils import (
            load_megatron_optimizer,
            offload_megatron_optimizer,
        )

        if hasattr(torch, "npu") and torch.npu.is_available():
            torch.npu.synchronize()
            torch.npu.empty_cache()
        if getattr(self, "_deferred_opt_load", False) and getattr(self, "optimizer", None) is not None:
            load_megatron_optimizer(self.optimizer)
            self._deferred_opt_load = False
        grad_norm = orig_opt_step(self)
        if getattr(self, "_is_offload_optimizer", False) and getattr(self, "optimizer", None) is not None:
            offload_megatron_optimizer(self.optimizer)
            self._deferred_opt_load = True
            if hasattr(torch, "npu") and torch.npu.is_available():
                torch.npu.empty_cache()
        return grad_norm

    cls.to = wrapped_to
    cls.optimizer_step = wrapped_opt_step
    cls._deferred_opt_patched = True


def _patch_fused_adam(mod):
    cls = getattr(mod, "FusedAdam", None)
    if cls is None or getattr(cls, "_lowmem_load_patched", False):
        return

    def load_state_dict_lowmem(self, state_dict):
        import torch

        saved_to_current_params = {}
        for saved_group, current_group in zip(
            state_dict["param_groups"],
            self.param_groups,
            strict=False,
        ):
            for saved_param_id, param in zip(
                saved_group["params"],
                current_group["params"],
                strict=False,
            ):
                saved_to_current_params[saved_param_id] = param

        saved_state_tensors = {}
        plain_uint8_placeholders = {}
        light_state = {}
        for param_id, param in saved_to_current_params.items():
            saved_state = state_dict["state"].get(param_id)
            if not isinstance(saved_state, dict):
                continue
            light_state[param_id] = {
                k: v for k, v in saved_state.items() if k not in ("exp_avg", "exp_avg_sq", "master_param")
            }
            for name in ("exp_avg", "exp_avg_sq", "master_param"):
                value = saved_state.get(name)
                if self._is_float8_state(value):
                    saved_state_tensors[(param, name)] = value.dequantize(dtype=torch.float32).detach().to("cpu")
                elif torch.is_tensor(value):
                    if (
                        name in ("exp_avg", "exp_avg_sq")
                        and value.dtype == torch.uint8
                        and self._state_dtype_for_name(name) == torch.uint8
                    ):
                        plain_uint8_placeholders[(param, name)] = value.detach().to("cpu")
                        continue
                    if name == "master_param" and not value.is_floating_point():
                        if not (self._stores_param_remainder(param) and value.dtype == torch.int16):
                            raise RuntimeError("An INT16 master_param checkpoint requires store_param_remainders=True.")
                    # Reuse NPU tensor zero-copy when dtype/device already match FP32/BF16;
                    # otherwise stage on CPU so peak NPU memory never exceeds 1x!
                    st_dtype = self._state_dtype_for_name(name)
                    if (
                        value.device == param.device
                        and value.dtype == st_dtype
                        and st_dtype in (torch.float32, torch.bfloat16)
                    ):
                        saved_state_tensors[(param, name)] = value.detach()
                    else:
                        saved_state_tensors[(param, name)] = value.detach().to("cpu")

        self.state.clear()
        if hasattr(torch, "npu") and torch.npu.is_available():
            torch.npu.empty_cache()

        light_sd = {**state_dict, "state": light_state}
        result = super(cls, self).load_state_dict(light_sd)
        self._scales = {}
        self._state_quantizers = {}
        self._step_tensors = {}
        self._fp8_adam_metadata_cache = {}
        for group in self.param_groups:
            group["step"] = self._step_to_int(group.get("step", 0))
            if group["params"]:
                self._get_group_step_tensor(group)

        for param in saved_to_current_params.values():
            state = self.state.get(param)
            if not isinstance(state, dict):
                continue

            for name in ("exp_avg", "exp_avg_sq"):
                placeholder = plain_uint8_placeholders.pop((param, name), None)
                if placeholder is not None:
                    state[name] = placeholder.to(device=param.device)
                    continue
                value = saved_state_tensors.pop((param, name), None)
                if value is not None:
                    self.set_scaled_state(param, name, value)

            master_param = saved_state_tensors.pop((param, "master_param"), None)
            if self.master_weights and (
                self._is_quantized_model_param(param) or param.dtype in (torch.float16, torch.bfloat16)
            ):
                if master_param is None:
                    master_param = (
                        torch.zeros_like(param, dtype=torch.int16)
                        if self._stores_param_remainder(param)
                        else (
                            param.dequantize(dtype=torch.float32).detach()
                            if self._is_quantized_model_param(param)
                            else param.detach().float()
                        )
                    )
                self.set_scaled_state(param, "master_param", master_param)
            else:
                state.pop("master_param", None)
                self._scale_dict(param).pop("master_param", None)

        if hasattr(torch, "npu") and torch.npu.is_available():
            torch.npu.empty_cache()
        return result

    cls.load_state_dict = load_state_dict_lowmem

    orig_state_dict = getattr(cls, "state_dict", None)
    orig_get_unscaled = getattr(cls, "get_unscaled_state", None)
    if orig_state_dict is not None and orig_get_unscaled is not None:

        @functools.wraps(orig_state_dict)
        def state_dict_lowmem(self, *args, **kwargs):
            prev = getattr(_TLS, "in_state_dict", False)
            _TLS.in_state_dict = True
            try:
                return orig_state_dict(self, *args, **kwargs)
            finally:
                _TLS.in_state_dict = prev

        @functools.wraps(orig_get_unscaled)
        def get_unscaled_lowmem(self, param, state_name, skip_unscale=False):
            if getattr(_TLS, "in_state_dict", False):
                import torch

                state = self.state[param]
                value = self._local_tensor(state[state_name])
                if value.device.type == "npu" and value.dtype in (torch.bfloat16, torch.float32):
                    if value.dtype == torch.bfloat16:
                        self._set_unit_state_scale(param, state_name)
                    return value.detach().to(device="cpu", dtype=torch.float32)
            return orig_get_unscaled(self, param, state_name, skip_unscale=skip_unscale)

        cls.state_dict = state_dict_lowmem
        cls.get_unscaled_state = get_unscaled_lowmem

    cls._lowmem_load_patched = True


def _patch_distrib_optimizer(mod):
    """Avoid +44 GiB NPU OOM in DistributedOptimizer._get_main_param_and_optimizer_states
    during checkpoint load/save when PAO stores exp_avg/exp_avg_sq in BF16 on NPU.
    Stages BF16->FP32 unscaled copies on CPU instead of allocating 2x FP32 on NPU."""
    cls = getattr(mod, "DistributedOptimizer", None)
    if cls is None or getattr(cls, "_lowmem_get_states_patched", False):
        return
    orig_get = getattr(cls, "_get_main_param_and_optimizer_states", None)
    if orig_get is None:
        return

    @functools.wraps(orig_get)
    def _lowmem_get_main_param_and_optimizer_states(self, model_param):
        import torch

        if not getattr(self.config, "use_precision_aware_optimizer_no_fp8_or_ds_fp8", False):
            return orig_get(self, model_param)
        group_index, group_order = self.model_param_group_index_map[model_param]
        sharded_model_param = self.optimizer.param_groups[group_index]["params"][group_order]
        opt_state = self.optimizer.state[sharded_model_param]
        tensors = {}
        for k, raw in opt_state.items():
            if not isinstance(raw, torch.Tensor):
                continue
            if hasattr(self.optimizer, "get_unscaled_state"):
                val = self.optimizer._local_tensor(raw) if hasattr(self.optimizer, "_local_tensor") else raw
                if val.dtype == torch.bfloat16 and val.device.type == "npu":
                    if hasattr(self.optimizer, "_set_unit_state_scale"):
                        self.optimizer._set_unit_state_scale(sharded_model_param, k)
                    tensors[k] = val.detach().to(device="cpu", dtype=torch.float32)
                    continue
                tensors[k] = self.optimizer.get_unscaled_state(sharded_model_param, k)
            else:
                tensors[k] = raw
        if "master_param" in tensors:
            tensors["param"] = tensors.pop("master_param")
        return tensors

    cls._get_main_param_and_optimizer_states = _lowmem_get_main_param_and_optimizer_states
    cls._lowmem_get_states_patched = True


def _patch_mindspeed_bridge_gdn(mod):
    """Replace buggy mindspeed_bridge chunk_gated_delta_rule (1e19-1e38 bwd grad explosion on Ascend 950DT)
    with MindSpeed's numerically exact & faster npu_chunk_gated_delta_rule."""
    if getattr(mod, "_npu_gdn_patched", False):
        return
    from mindspeed.core.ssm.npu_chunk_gated_delta_rule import (
        chunk_gated_delta_rule as _npu_chunk_gated_delta_rule,
    )

    if hasattr(mod, "chunk_gated_delta_rule"):
        mod.chunk_gated_delta_rule = _npu_chunk_gated_delta_rule
        mod._npu_gdn_patched = True
        print(
            "[GDN_FIX] patched mindspeed_bridge.chunk_gated_delta_rule -> "
            "mindspeed.core.ssm.npu_chunk_gated_delta_rule",
            flush=True,
        )


_TARGETS = {
    "mindspeed_bridge.models.qwen_vl.modelling_qwen3_vl.chunk_gated_delta_rule": _patch_mindspeed_bridge_gdn,
    "megatron.core.optimizer.distrib_optimizer": _patch_distrib_optimizer,
    "transformer_engine.pytorch.optimizers.fused_adam": _patch_fused_adam,
    "verl.workers.engine.megatron.transformer_impl": _patch_megatron_deferred_opt,
    "megatron.core.dist_checkpointing.strategies.filesystem_async": _patch_megatron_filesystem_async_streaming,
    "verl.utils.megatron.dist_checkpointing": _patch_verl_dist_checkpointing,
}


class _FusedAdamFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in _TARGETS:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            return None
        orig_exec = spec.loader.exec_module

        def exec_module(module):
            orig_exec(module)
            _TARGETS[fullname](module)

        spec.loader.exec_module = exec_module
        return spec


def install():
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True
    sys.meta_path.insert(0, _FusedAdamFinder())
    for name, fn in _TARGETS.items():
        mod = sys.modules.get(name)
        if mod is not None:
            fn(mod)

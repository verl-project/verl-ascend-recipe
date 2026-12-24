"""Unified startup hook for BF16 / MXFP8 / H2 / H3+ / Pure W4A4 DAPO 8K RL on Ascend 950DT."""

import functools
import importlib.abc
import importlib.machinery
import os
import sys

_TE_NOCACHE_TARGETS = {
    "transformer_engine.pytorch.module.linear": ("Linear", 1),
    "transformer_engine.pytorch.module.layernorm_linear": ("LayerNormLinear", 1),
    "transformer_engine.pytorch.module.layernorm_mlp": ("LayerNormMLP", 1),
    "transformer_engine.pytorch.module.grouped_linear": ("GroupedLinear", 2),
}


def _patch_te_nocache(mod, cls_name: str, pos_idx: int) -> None:
    cls = getattr(mod, cls_name, None)
    if cls is None:
        return
    orig = getattr(cls, "forward", None)
    if orig is None or getattr(orig, "_te_nocache_patched", False):
        return

    @functools.wraps(orig)
    def nocache_fwd(self, *args, **kwargs):
        if "is_first_microbatch" in kwargs:
            kwargs["is_first_microbatch"] = None
        if len(args) > pos_idx:
            args = list(args)
            args[pos_idx] = None
            args = tuple(args)
        return orig(self, *args, **kwargs)

    nocache_fwd._te_nocache_patched = True
    cls.forward = nocache_fwd


class _TENoCacheFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in _TE_NOCACHE_TARGETS:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            return None
        orig_exec = spec.loader.exec_module
        cls_name, pos_idx = _TE_NOCACHE_TARGETS[fullname]

        def exec_module(module):
            orig_exec(module)
            _patch_te_nocache(module, cls_name, pos_idx)

        spec.loader.exec_module = exec_module
        return spec


def _patch_ckpt_save_guard(mod) -> None:
    cls = getattr(mod, "MegatronCheckpointManager", None)
    if cls is None or getattr(cls, "_sync_ckpt_guard_patched", False):
        return
    orig_save_hf = getattr(cls, "_save_model_as_hf_via_bridge", None)
    if orig_save_hf is not None:

        @functools.wraps(orig_save_hf)
        def wrapped_save_hf(self, *args, **kwargs):
            import sync_opt_hook

            prev = getattr(sync_opt_hook, "_IN_CKPT_SAVE", False)
            sync_opt_hook._IN_CKPT_SAVE = True
            try:
                return orig_save_hf(self, *args, **kwargs)
            finally:
                sync_opt_hook._IN_CKPT_SAVE = prev

        cls._save_model_as_hf_via_bridge = wrapped_save_hf
    cls._sync_ckpt_guard_patched = True


class _CkptGuardFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != "verl.utils.checkpoint.megatron_checkpoint_manager":
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            return None
        orig_exec = spec.loader.exec_module

        def exec_module(module):
            orig_exec(module)
            _patch_ckpt_save_guard(module)

        spec.loader.exec_module = exec_module
        return spec


class _SafeGlobalsMXFP4Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname != "megatron.core.safe_globals":
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            return None
        orig_exec = spec.loader.exec_module

        def exec_module(module):
            orig_exec(module)
            cls = getattr(module, "SafeUnpickler", None)
            if cls is not None and not getattr(cls, "_mxfp4_safe_patched", False):
                orig_find = cls.find_class
                cls._SAFE_CLASSES = frozenset(
                    set(cls._SAFE_CLASSES)
                    | {
                        ("transformer_engine.common.recipe", "MXFP4BlockScaling"),
                        ("transformer_engine.common.recipe", "CustomRecipe"),
                        ("transformer_engine.common.recipe", "Recipe"),
                        ("w4a4_e2e_hook", "make_mxfp4_recipe"),
                    }
                )

                @functools.wraps(orig_find)
                def find_class(self, mod_name: str, name: str):
                    if mod_name == "transformer_engine.common.recipe":
                        return super(cls, self).find_class(mod_name, name)
                    return orig_find(self, mod_name, name)

                cls.find_class = find_class
                cls._mxfp4_safe_patched = True

        spec.loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, _SafeGlobalsMXFP4Finder())

if os.environ.get("TE_DISABLE_FP8_WEIGHT_CACHE") == "1":
    sys.meta_path.insert(0, _TENoCacheFinder())
    for _m, (_c, _idx) in _TE_NOCACHE_TARGETS.items():
        if _m in sys.modules:
            _patch_te_nocache(sys.modules[_m], _c, _idx)

if os.environ.get("MXFP8_SYNC_OPT_MODE", "").strip():
    import sync_opt_hook

    sync_opt_hook.install()
    sys.meta_path.insert(0, _CkptGuardFinder())

if os.environ.get("W4A4_HYBRID_ENABLED") == "1":
    import w4a4_hybrid_hook

    w4a4_hybrid_hook.install()

try:
    import resume_oom_fix_hook

    resume_oom_fix_hook.install()
except ImportError:
    pass


# Ascend 950DT driver 25.1.rc5 + CANN 9.2.1 workaround:
# Large AllGather (>64MB total output) triggers level-1 DEV_NET AicpuAllGatherSoleMeshConcur
# and hangs in GetSocket (EI0006), whereas <=64MB stays on level-0 HCCS/UB (~1ms per 64MB).
# Transparently chunk NPU all_gather_into_tensor / _all_gather_base / all_gather to <=64MB.
_HCCL_AG_CHUNK_MB = int(os.environ.get("HCCL_AG_CHUNK_MB", "64"))
_HCCL_AG_LOGGED = False


class _DoneWork:
    def wait(self, timeout=None):
        return True

    def is_completed(self):
        return True

    def is_success(self):
        return True

    def synchronize(self):
        return None


def _patch_dist_all_gather(c10d_mod, dist_mod=None) -> None:
    if _HCCL_AG_CHUNK_MB <= 0:
        return
    orig_ag_tensor = getattr(c10d_mod, "all_gather_into_tensor", None)
    if orig_ag_tensor is None:
        return
    if getattr(orig_ag_tensor, "_hccl_ag_chunk_patched", False):
        if dist_mod is not None:
            dist_mod.all_gather_into_tensor = orig_ag_tensor
            if hasattr(dist_mod, "_all_gather_base"):
                dist_mod._all_gather_base = orig_ag_tensor
            if hasattr(c10d_mod, "all_gather"):
                dist_mod.all_gather = c10d_mod.all_gather
        return
    max_bytes = _HCCL_AG_CHUNK_MB * 1024 * 1024
    import torch

    def _chunked_ag_into_tensor(output_tensor, input_tensor, group=None, async_op=False):
        global _HCCL_AG_LOGGED
        if (
            output_tensor.device.type == "npu"
            and output_tensor.is_contiguous()
            and output_tensor.numel() * output_tensor.element_size() > max_bytes
        ):
            world = c10d_mod.get_world_size(group)
            if (
                world > 1
                and output_tensor.numel() == world * input_tensor.numel()
                and output_tensor.element_size() == input_tensor.element_size()
            ):
                if not _HCCL_AG_LOGGED:
                    _HCCL_AG_LOGGED = True
                    try:
                        rk = c10d_mod.get_rank()
                    except Exception:
                        rk = -1
                    if rk == 0:
                        tot_mb = output_tensor.numel() * output_tensor.element_size() / (1024 * 1024)
                        print(
                            f"[HCCL_AG_CHUNK] Chunking {tot_mb:.1f}MB all_gather_into_tensor "
                            f"into <={_HCCL_AG_CHUNK_MB}MB slices (world={world})",
                            flush=True,
                        )
                elem_sz = output_tensor.element_size()
                per_rank_elems = max(1, max_bytes // (world * elem_sz))
                # Clone input_tensor because Megatron's local_data_view aliases output_tensor.
                inp_1d = input_tensor.contiguous().clone().view(-1)
                n = inp_1d.numel()
                out_2d = output_tensor.view(world, n)
                for start in range(0, n, per_rank_elems):
                    end = min(start + per_rank_elems, n)
                    c_in = inp_1d[start:end].contiguous()
                    c_out = torch.empty((world, end - start), dtype=output_tensor.dtype, device=output_tensor.device)
                    orig_ag_tensor(c_out, c_in, group=group, async_op=False)
                    for r in range(world):
                        out_2d[r, start:end].copy_(c_out[r])
                return _DoneWork() if async_op else None
        return orig_ag_tensor(output_tensor, input_tensor, group=group, async_op=async_op)

    _chunked_ag_into_tensor._hccl_ag_chunk_patched = True
    c10d_mod.all_gather_into_tensor = _chunked_ag_into_tensor
    if hasattr(c10d_mod, "_all_gather_base"):
        c10d_mod._all_gather_base = _chunked_ag_into_tensor

    orig_ag_list = getattr(c10d_mod, "all_gather", None)
    if orig_ag_list is not None and not getattr(orig_ag_list, "_hccl_ag_chunk_patched", False):

        def _chunked_ag_list(tensor_list, tensor, group=None, async_op=False):
            if (
                tensor.device.type == "npu"
                and len(tensor_list) > 1
                and len(tensor_list) * tensor.numel() * tensor.element_size() > max_bytes
            ):
                world = c10d_mod.get_world_size(group)
                if len(tensor_list) == world and all(
                    t.device.type == "npu"
                    and t.is_contiguous()
                    and t.numel() == tensor.numel()
                    and t.dtype == tensor.dtype
                    for t in tensor_list
                ):
                    elem_sz = tensor.element_size()
                    per_rank_elems = max(1, max_bytes // (world * elem_sz))
                    inp_1d = tensor.contiguous().view(-1)
                    n = inp_1d.numel()
                    for start in range(0, n, per_rank_elems):
                        end = min(start + per_rank_elems, n)
                        c_in = inp_1d[start:end].contiguous()
                        c_out = torch.empty((world, end - start), dtype=tensor.dtype, device=tensor.device)
                        orig_ag_tensor(c_out, c_in, group=group, async_op=False)
                        for r in range(world):
                            tensor_list[r].view(-1)[start:end].copy_(c_out[r])
                    return _DoneWork() if async_op else None
            return orig_ag_list(tensor_list, tensor, group=group, async_op=async_op)

        _chunked_ag_list._hccl_ag_chunk_patched = True
        c10d_mod.all_gather = _chunked_ag_list

    if dist_mod is not None:
        dist_mod.all_gather_into_tensor = _chunked_ag_into_tensor
        if hasattr(dist_mod, "_all_gather_base"):
            dist_mod._all_gather_base = _chunked_ag_into_tensor
        if orig_ag_list is not None:
            dist_mod.all_gather = c10d_mod.all_gather


class _NullCoalescingManager:
    def __init__(self, group=None, device=None, async_ops=False):
        self._work = _DoneWork()

    def __enter__(self):
        return self._work

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False


def _patch_megatron_param_sync(pbuf_mod) -> None:
    if _HCCL_AG_CHUNK_MB <= 0:
        return
    cls = getattr(pbuf_mod, "_ParamAndGradBucketGroup", None)
    if cls is None or getattr(cls, "_hccl_ag_nocoalesce_patched", False):
        return
    orig_start = getattr(cls, "start_param_sync", None)
    if orig_start is None:
        return

    @functools.wraps(orig_start)
    def wrapped_start_param_sync(self, *args, **kwargs):
        orig_cm = getattr(pbuf_mod, "_coalescing_manager", None)
        pbuf_mod._coalescing_manager = _NullCoalescingManager
        try:
            return orig_start(self, *args, **kwargs)
        finally:
            if orig_cm is not None:
                pbuf_mod._coalescing_manager = orig_cm

    cls.start_param_sync = wrapped_start_param_sync
    cls._hccl_ag_nocoalesce_patched = True


class _HcclAllGatherChunkFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in (
            "torch.distributed.distributed_c10d",
            "torch.distributed",
            "torch_npu",
            "megatron.core.distributed.param_and_grad_buffer",
        ):
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            return None
        orig_exec = spec.loader.exec_module

        def exec_module(module):
            orig_exec(module)
            c10d = sys.modules.get("torch.distributed.distributed_c10d")
            dist = sys.modules.get("torch.distributed")
            if c10d is not None:
                _patch_dist_all_gather(c10d, dist)
            if fullname == "megatron.core.distributed.param_and_grad_buffer":
                _patch_megatron_param_sync(module)

        spec.loader.exec_module = exec_module
        return spec


if _HCCL_AG_CHUNK_MB > 0:
    sys.meta_path.insert(0, _HcclAllGatherChunkFinder())
    if "torch.distributed.distributed_c10d" in sys.modules:
        _patch_dist_all_gather(
            sys.modules["torch.distributed.distributed_c10d"],
            sys.modules.get("torch.distributed"),
        )

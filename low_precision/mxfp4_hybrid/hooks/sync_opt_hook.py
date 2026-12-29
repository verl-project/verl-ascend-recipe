"""Non-invasive MXFP8 weight-sync optimization & telemetry hook.

Modes (via MXFP8_SYNC_OPT_MODE):
  - baseline         : No algorithmic change; measures exact per-rank AllGather/Quant/IPC/Reload stats.
  - vec_clamp        : 1-line AI Vector fix replacing scale.clamp_min(105) with torch.maximum(scale, c105).
  - quant_before_ag  : vec_clamp + quantize local expert shard BEFORE EP AllGather (halves physical HCCL traffic,
                       8x less quant work, 100% topology-agnostic, 100% bitwise-identical).
  - ep_local_only    : vec_clamp (if MXFP8) + skip EP AllGather when Actor EP == Rollout EP == 8
                       (exports only local 16 experts per rank; works for both BF16 and MXFP8).
  - ep_local_batched : ep_local_only + 16-expert batched MXFP8 quantization with torch.maximum
                       (combines zero EP AllGather + 16x fewer quant launches + zero AICPU ClipByValueV2).
"""

import functools
import importlib.abc
import importlib.machinery
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

MODE = os.environ.get("MXFP8_SYNC_OPT_MODE", "").strip()
_INSTALLED = False

_EXPERT_WEIGHT_RE = re.compile(r".*\.experts\.\d+\.(?:gate_proj|up_proj|down_proj)\.weight$")

_STATE = {
    "in_sync": False,
    "step": 0,
    "ag_calls": 0,
    "ag_input_bytes": 0,
    "ag_s": 0.0,
    "quant_calls": 0,
    "quant_s": 0.0,
    "batched_experts": 0,
    "batched_checked": 0,
    "sender_s": 0.0,
    "sender_next_s": 0.0,
    "sender_ack_s": 0.0,
    "sender_buckets": 0,
    "ipc_bytes": 0,
    "ipc_tensors": 0,
    "ipc_bytes_by_dtype": {},
    "receiver_s": 0.0,
    "receiver_load_s": 0.0,
    "receiver_buckets": 0,
    "receiver_tensors": 0,
}

_C105_CACHE = {}


def _get_c105(device):
    import torch

    key = str(device)
    t = _C105_CACHE.get(key)
    if t is None:
        t = torch.tensor(105, dtype=torch.uint8, device=device)
        _C105_CACHE[key] = t
    return t


def _quant_mxfp8_vec_raw(weight):
    """Bitwise-identical AI Vector MXFP8 quantization (zero AICPU ClipByValueV2)."""
    import torch
    import torch_npu

    width = weight.shape[-1]
    group_count = (width + 31) // 32
    flat = weight.reshape(-1, width).contiguous()
    quantized, scale = torch_npu.npu_dynamic_mx_quant(
        flat,
        axis=-1,
        dst_type=torch.float8_e4m3fn,
        round_mode="rint",
        block_size=32,
        scale_alg=1,
        max_low_bound=1e-4,
    )
    scale = scale.view(torch.uint8).reshape(flat.shape[0], -1)[:, :group_count]
    scale = torch.maximum(scale, _get_c105(scale.device)).reshape(*weight.shape[:-1], group_count).contiguous()
    return quantized.reshape_as(weight), scale


def _quant_mxfp8_vec(weight):
    t0 = time.perf_counter()
    q, s = _quant_mxfp8_vec_raw(weight)
    _STATE["quant_calls"] += 1
    _STATE["quant_s"] += time.perf_counter() - t0
    return q, s


def _reset_step_stats():
    _STATE["step"] += 1
    for k in (
        "ag_calls",
        "ag_input_bytes",
        "quant_calls",
        "batched_experts",
        "batched_checked",
        "sender_buckets",
        "ipc_bytes",
        "ipc_tensors",
        "receiver_buckets",
        "receiver_tensors",
    ):
        _STATE[k] = 0
    for k in ("ag_s", "quant_s", "sender_s", "sender_next_s", "sender_ack_s", "receiver_s", "receiver_load_s"):
        _STATE[k] = 0.0
    _STATE["ipc_bytes_by_dtype"] = {}


def _flush_stats(role):
    stats_root = os.environ.get("SYNC_OPT_STATS_DIR", "").strip()
    if not stats_root:
        return
    rank = os.environ.get("RANK", os.environ.get("LOCAL_RANK", str(os.getpid())))
    out_dir = Path(stats_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    snap = dict(_STATE)
    snap["role"] = role
    snap["mode"] = MODE
    snap["rank"] = rank
    snap["pid"] = os.getpid()
    (out_dir / f"{role}_rank{rank}_pid{os.getpid()}_step{_STATE['step']}.json").write_text(json.dumps(snap, indent=2))


def _patch_compressed_tensors(mod):
    orig = getattr(mod, "_compress_weight", None)
    if orig is not None and not getattr(orig, "_sync_opt_patched", False):

        @functools.wraps(orig)
        def wrapped_compress(weight, scheme, *, global_scale=None):
            preset = mod._preset_of(scheme)
            if weight.device.type == "npu" and preset == ("MXFP8", None):
                if MODE in ("vec_clamp", "quant_before_ag", "ep_local_only", "ep_local_batched"):
                    q, s = _quant_mxfp8_vec(weight)
                    return {"weight": q, "weight_scale": s}
                else:
                    t0 = time.perf_counter()
                    res = orig(weight, scheme, global_scale=global_scale)
                    _STATE["quant_calls"] += 1
                    _STATE["quant_s"] += time.perf_counter() - t0
                    return res
            return orig(weight, scheme, global_scale=global_scale)

        wrapped_compress._sync_opt_patched = True
        mod._compress_weight = wrapped_compress

    if MODE == "ep_local_batched":
        qcls = getattr(mod, "CompressedTensorsWeightQuantizer", None)
        if qcls is not None and not getattr(qcls.__call__, "_sync_opt_batched", False):
            orig_call = qcls.__call__
            batch_size = int(os.environ.get("MXFP8_EXPERT_QUANT_BATCH", "16"))

            @functools.wraps(orig_call)
            def batched_call(self, weights):
                import torch

                def _flush(chunk):
                    groups = defaultdict(list)
                    for idx, (name, tensor, scheme, preset) in enumerate(chunk):
                        groups[(id(scheme), preset, tensor.shape, tensor.dtype, tensor.device)].append(idx)
                    by_index = {}
                    for (_, preset, _, _, _), indices in groups.items():
                        is_fp4 = preset == ("MXFP4", None)
                        if is_fp4:
                            import w4a4_e2e_hook

                            q_fn = w4a4_e2e_hook._quant_mxfp4_vec
                            q_raw = w4a4_e2e_hook._quant_mxfp4_vec_raw
                            w_key = "weight_packed"
                        else:
                            q_fn = _quant_mxfp8_vec
                            q_raw = _quant_mxfp8_vec_raw
                            w_key = "weight"
                        if len(indices) == 1:
                            idx = indices[0]
                            q, s = q_fn(chunk[idx][1])
                            by_index[idx] = (q, s, w_key)
                            _STATE["batched_experts"] += 1
                            continue
                        batch = torch.stack([chunk[i][1] for i in indices], dim=0)
                        q_batch, s_batch = q_fn(batch)
                        _STATE["batched_experts"] += len(indices)
                        for pos, idx in enumerate(indices):
                            name, orig_t, _, _ = chunk[idx]
                            q_i = q_batch[pos]
                            s_i = s_batch[pos]
                            if _STATE["step"] <= 1 and name.startswith("model.layers.0."):
                                ref_q, ref_s = q_raw(orig_t)
                                if not (
                                    torch.equal(
                                        q_i.contiguous().view(torch.uint8), ref_q.contiguous().view(torch.uint8)
                                    )
                                    and torch.equal(s_i.contiguous(), ref_s.contiguous())
                                ):
                                    raise ValueError(f"Batched {preset[0]} mismatch on {name}")
                                _STATE["batched_checked"] += 1
                            by_index[idx] = (q_i, s_i, w_key)
                    for idx, (name, _, _, _) in enumerate(chunk):
                        prefix = name[: -len("weight")]
                        q_i, s_i, w_key = by_index[idx]
                        yield prefix + self._compressed_key(w_key), q_i
                        yield prefix + self._compressed_key("weight_scale"), s_i

                chunk = []
                for name, tensor in weights:
                    if (
                        tensor.device.type == "npu"
                        and tensor.ndim == 2
                        and _EXPERT_WEIGHT_RE.fullmatch(name) is not None
                    ):
                        scheme = self._scheme_for(name, tensor)
                        preset = mod._preset_of(scheme) if scheme is not None else None
                        if preset in (("MXFP8", None), ("MXFP4", None)):
                            chunk.append((name, tensor, scheme, preset))
                            if len(chunk) >= batch_size:
                                yield from _flush(chunk)
                                chunk.clear()
                            continue
                    if chunk:
                        yield from _flush(chunk)
                        chunk.clear()
                    yield from orig_call(self, ((name, tensor),))
                if chunk:
                    yield from _flush(chunk)

            batched_call._sync_opt_batched = True
            qcls.__call__ = batched_call


def _patch_param_mapping(mod):
    cls = getattr(mod, "MegatronParamMapping", None)
    if cls is None:
        return
    orig = getattr(cls, "gather_from_ep_ranks", None)
    if orig is None or getattr(orig, "_sync_opt_patched", False):
        return

    @functools.wraps(orig)
    def wrapped_gather_ep(self, megatron_weights, megatron_module, hf_param_name):
        import torch
        import torch.distributed as dist

        if self.ep_size == 1 or megatron_weights is None:
            return orig(self, megatron_weights, megatron_module, hf_param_name)

        # Mode: ep_local_only / ep_local_batched (colocated Actor EP == Rollout EP == 8, zero EP AllGather!)
        if MODE in ("ep_local_only", "ep_local_batched") and not globals().get("_IN_CKPT_SAVE", False):
            return {str(hf_param_name): megatron_weights}

        # Mode: quant_before_ag (quantize local expert shard FIRST, AllGather packed E4M3+uint8 scale!)
        if (
            MODE == "quant_before_ag"
            and megatron_weights.device.type == "npu"
            and megatron_weights.ndim == 2
            and megatron_weights.dtype == torch.bfloat16
            and megatron_weights.shape[-1] % 32 == 0
            and str(hf_param_name).endswith(".weight")
        ):
            if megatron_module is None:
                num_experts_per_rank = self.broadcast_obj_from_pp_rank(None, "num_experts_per_rank")
            else:
                model_config = self._get_config(megatron_module)
                num_experts = model_config.num_moe_experts
                num_experts_per_rank = num_experts // self.ep_size
                num_experts_per_rank = self.broadcast_obj_from_pp_rank(num_experts_per_rank, "num_experts_per_rank")

            global_expert_number = mod.extract_expert_number_from_param(self.megatron_param)
            local_expert_number = global_expert_number % num_experts_per_rank
            gathered_names = [
                re.sub(
                    r"experts\.(\d+)",
                    f"experts.{int(local_expert_number) + num_experts_per_rank * i}",
                    str(hf_param_name),
                )
                for i in range(self.ep_size)
            ]

            q, s = _quant_mxfp8_vec(megatron_weights)
            out_rows, in_cols = megatron_weights.shape
            gc = s.shape[-1]
            q_bytes = q.view(torch.uint8).reshape(-1)
            s_bytes = s.view(torch.uint8).reshape(-1)
            q_len = q_bytes.numel()
            packed = torch.cat([q_bytes, s_bytes], dim=0)

            out_buf = torch.empty((self.ep_size, packed.numel()), dtype=torch.uint8, device=packed.device)
            t0 = time.perf_counter()
            dist.all_gather_into_tensor(out_buf, packed, group=self.ep_group)
            _STATE["ag_calls"] += 1
            _STATE["ag_input_bytes"] += packed.nbytes
            _STATE["ag_s"] += time.perf_counter() - t0

            weights_dict = {}
            for i, pname in enumerate(gathered_names):
                row_buf = out_buf[i]
                w_i = row_buf[:q_len].view(torch.float8_e4m3fn).reshape(out_rows, in_cols)
                s_i = row_buf[q_len:].reshape(out_rows, gc)
                weights_dict[pname] = w_i
                weights_dict[pname[: -len("weight")] + "weight_scale"] = s_i
            return weights_dict

        # Default (baseline / vec_clamp): measure original BF16 AllGather
        t0 = time.perf_counter()
        res = orig(self, megatron_weights, megatron_module, hf_param_name)
        _STATE["ag_calls"] += 1
        _STATE["ag_input_bytes"] += megatron_weights.nbytes
        _STATE["ag_s"] += time.perf_counter() - t0
        return res

    wrapped_gather_ep._sync_opt_patched = True
    cls.gather_from_ep_ranks = wrapped_gather_ep


def _patch_bucketed_transfer(mod):
    sender_cls = getattr(mod, "BucketedWeightSender", None)
    if sender_cls is not None and not getattr(sender_cls.async_send_weights, "_sync_opt_patched", False):
        orig_send = sender_cls.async_send_weights
        orig_req = sender_cls._request

        @functools.wraps(orig_req)
        def wrapped_req(self, message, *, is_last=False):
            t0 = time.perf_counter()
            r = orig_req(self, message, is_last=is_last)
            if isinstance(message, dict) and "bucket_meta" in message:
                _STATE["sender_ack_s"] += time.perf_counter() - t0
                _STATE["sender_buckets"] += 1
            return r

        @functools.wraps(orig_send)
        async def wrapped_send(self, weights):
            _reset_step_stats()
            _STATE["in_sync"] = True
            t_start = time.perf_counter()

            async def timed_iter(gen):
                from verl.workers.rollout.utils import ensure_async_iterator

                ait = ensure_async_iterator(gen)
                while True:
                    t0 = time.perf_counter()
                    try:
                        name, tensor = await ait.__anext__()
                    except StopAsyncIteration:
                        break
                    _STATE["sender_next_s"] += time.perf_counter() - t0
                    _STATE["ipc_bytes"] += tensor.nbytes
                    _STATE["ipc_tensors"] += 1
                    dt = str(tensor.dtype)
                    _STATE["ipc_bytes_by_dtype"][dt] = _STATE["ipc_bytes_by_dtype"].get(dt, 0) + tensor.nbytes
                    yield name, tensor

            try:
                return await orig_send(self, timed_iter(weights))
            finally:
                _STATE["sender_s"] = time.perf_counter() - t_start
                _STATE["in_sync"] = False
                _flush_stats("sender")

        wrapped_send._sync_opt_patched = True
        sender_cls._request = wrapped_req
        sender_cls.async_send_weights = wrapped_send

    recv_cls = getattr(mod, "BucketedWeightReceiver", None)
    if recv_cls is not None and not getattr(recv_cls.receive_weights, "_sync_opt_patched", False):
        orig_recv = recv_cls.receive_weights

        @functools.wraps(orig_recv)
        def wrapped_recv(self, on_bucket_received, *args, **kwargs):
            _reset_step_stats()
            t_start = time.perf_counter()

            def timed_cb(weights, is_last):
                t0 = time.perf_counter()
                _STATE["receiver_buckets"] += 1
                _STATE["receiver_tensors"] += len(weights)
                res = on_bucket_received(weights, is_last)
                _STATE["receiver_load_s"] += time.perf_counter() - t0
                return res

            try:
                return orig_recv(self, timed_cb, *args, **kwargs)
            finally:
                _STATE["receiver_s"] = time.perf_counter() - t_start
                _flush_stats("receiver")

        wrapped_recv._sync_opt_patched = True
        recv_cls.receive_weights = wrapped_recv


_TARGET_HOOKS = {
    "verl.utils.qat.compressed_tensors": _patch_compressed_tensors,
    "megatron.bridge.models.conversion.param_mapping": _patch_param_mapping,
    "verl.workers.rollout.vllm_rollout.bucketed_weight_transfer": _patch_bucketed_transfer,
}


class _SyncOptFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in _TARGET_HOOKS:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            return None
        orig_exec = spec.loader.exec_module

        def exec_module(module):
            orig_exec(module)
            _TARGET_HOOKS[fullname](module)

        spec.loader.exec_module = exec_module
        return spec


def install():
    global _INSTALLED
    if _INSTALLED or not MODE:
        return
    _INSTALLED = True
    sys.meta_path.insert(0, _SyncOptFinder())
    for name, fn in _TARGET_HOOKS.items():
        if name in sys.modules:
            fn(sys.modules[name])

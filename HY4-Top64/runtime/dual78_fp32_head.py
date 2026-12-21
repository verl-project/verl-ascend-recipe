"""Honor the HY4 checkpoint FP32 vocabulary projection on the Actor."""

import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F


def install(model):
    out = Path(os.environ["HY4_TOP64_OUT"])
    if not (out / "fp32-vocab-head").is_file() or getattr(model, "_hy4_vocab_checked", False):
        return
    matches = [
        (name, layer)
        for name, layer in model.named_modules()
        if name == "output_layer" or name.endswith(".output_layer")
    ]
    from megatron.core import parallel_state as mpu

    if not matches and not mpu.is_pipeline_last_stage():
        model._hy4_vocab_checked = True
        return
    if len(matches) != 1:
        raise RuntimeError(f"Expected one actual vocabulary head on final stage, found {[name for name, _ in matches]}")
    name, head = matches[0]
    config = json.loads((Path(os.environ["MODEL_PATH"]) / "config.json").read_text())
    if config.get("enable_lm_head_fp32") is not True:
        raise ValueError("Checkpoint does not request an FP32 LM head")
    native = head.forward

    def forward(input_, weight=None, runtime_gather_output=None):
        from megatron.core.tensor_parallel.mappings import (
            gather_from_sequence_parallel_region,
            gather_from_tensor_model_parallel_region,
        )
        from nine_o_projection import NativeVJP

        w = head.weight if weight is None else weight
        tp = head.tp_group
        if (
            dist.get_world_size(tp) != 4
            or w.shape != (30208, 6144)
            or w.dtype != torch.bfloat16
            or input_.dtype != w.dtype
            or getattr(head, "bias", None) is not None
        ):
            raise RuntimeError("Unexpected HY4 vocabulary shard or dtype")
        gather = head.gather_output if runtime_gather_output is None else runtime_gather_output
        with torch.no_grad():
            x = gather_from_sequence_parallel_region(input_, group=tp) if head.sequence_parallel else input_
            x = x.float()
            local = F.linear(x, w.float())
            logits = gather_from_tensor_model_parallel_region(local, group=tp) if gather else local
        if torch.is_grad_enabled() and (input_.requires_grad or w.requires_grad):
            original, bias = native(input_, weight=weight, runtime_gather_output=runtime_gather_output)
            if bias is not None or original.shape != logits.shape:
                raise RuntimeError("HY4 native vocabulary gradient layout changed")
            logits = NativeVJP.apply(original, logits)
        if not getattr(head, "_hy4_vocab_observed", False):
            print(
                f"HY4 real FP32 vocabulary head name={name} rank={dist.get_rank()} "
                f"output={logits.dtype} shape={tuple(logits.shape)}",
                flush=True,
            )
            head._hy4_vocab_observed = True
        return logits, None

    head.forward = forward
    head._hy4_fp32_head = True
    model._hy4_vocab_checked = True

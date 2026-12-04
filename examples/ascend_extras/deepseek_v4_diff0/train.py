# ruff: noqa: E402
import faulthandler
import os

faulthandler.dump_traceback_later(180, repeat=True)
from pathlib import Path

from support import experiment_config

config = experiment_config()

import torch
from tensordict import TensorDict
from vllm_ascend.utils import bootstrap_custom_op_env

bootstrap_custom_op_env()
import vllm_ascend.vllm_ascend_C  # noqa: F401 -- registers native sparse/compressor operators
from fsdp_turbo.utils.device import set_accelerator_compatible

set_accelerator_compatible()
rank = int(os.environ["LOCAL_RANK"])
torch.npu.set_device(rank)
torch.distributed.init_process_group("hccl")
import examples.deepseekv4.modeling_deepseek_v4  # noqa: F401 -- FSDPTurbo model adapter registration

from verl.experimental.deepseek_v4_batch_invariant.modeling import install

install()
from verl.trainer.config import CheckpointConfig
from verl.utils import tensordict_utils as tu
from verl.workers.config import FSDPEngineConfig, FSDPOptimizerConfig, HFModelConfig
from verl.workers.engine.fsdp.fsdp_turbo_impl import FSDPTurboEngineWithLMHead

r = Path(os.environ["DIFF0_ROOT"])
run = r / "runs" / os.environ["DIFF0_RUN"]
run.mkdir(exist_ok=True)
mc = HFModelConfig(
    path=str(r / "proxy4"),
    trust_remote_code=True,
    use_remove_padding=True,
    enable_gradient_checkpointing=False,
    override_config={"attn_implementation": "eager", "_experts_implementation": "grouped_mm"},
)
turbo = dict(
    distributed=dict(
        fully_shard_parallel_size=8,
        fsdp_plan=dict(
            apply_modules={"model.embed_tokens": {}, "model.layers.{*}": {}, "lm_head": {}},
            hook_modules=["model.layers.{*}"],
            param_dtype=None,
            cpu_offload=True,
        ),
    ),
    memory=dict(recompute=True, recompute_plan=["model.layers.{*}"]),
)
ec = FSDPEngineConfig(
    strategy="fsdp_turbo",
    model_dtype="bf16",
    fsdp_size=8,
    offload_policy=True,
    param_offload=True,
    optimizer_offload=True,
    use_torch_compile=False,
    batch_invariant=True,
    use_dynamic_bsz=False,
    micro_batch_size_per_gpu=1,
    infer_micro_batch_size_per_gpu=1,
    turbo_config=turbo,
)
oc = FSDPOptimizerConfig(lr=1e-5, total_training_steps=config["steps"], weight_decay=0.0, clip_grad=1.0)
engine = FSDPTurboEngineWithLMHead(mc, ec, oc, CheckpointConfig())
print("ENGINE_INITIALIZE", rank, flush=True)
engine.initialize()
print("ENGINE_READY", rank, flush=True)

import asyncio
import dataclasses
import time

from support import publish, wait_json

from verl.checkpoint_engine.hccl_checkpoint_engine import HCCLCheckpointEngine
from verl.experimental.deepseek_v4_batch_invariant.weight_mapping import serving_weights

sync = HCCLCheckpointEngine(64 * 1024**2, is_master=rank == 0)
meta = sync.prepare()
if rank == 0:
    publish(run / "sync-metadata.json", dataclasses.asdict(meta))
meta_objects = [meta]
torch.distributed.broadcast_object_list(meta_objects, src=0)
meta = meta_objects[0]
sync.init_process_group(0 if rank == 0 else -1, 2, meta)
time.sleep(2)
records = []


def objective(model_output, data, dp_group):
    lp = model_output["log_probs"].values()
    m = data["loss_mask"].values()
    return -(lp * m).sum() / m.sum(), {}


for version in range(config["steps"] + 1):
    weights, _ = engine.get_per_tensor_param()
    if rank == 0:
        publish(run / f"ready-send-v{version}.json", dict(version=version))
    print("SEND_VERSION", rank, version, flush=True)
    asyncio.run(sync.send_weights(serving_weights(weights), version))
    torch.distributed.barrier()
    print("SENT_VERSION", rank, version, flush=True)
    rollout = wait_json(run / f"rollout-v{version}.json")
    for case, (prompt, receipt) in enumerate(zip(rollout["prompts"], rollout["single"], strict=True)):
        ids = torch.tensor(prompt + receipt["tokens"])
        n = ids.numel()
        mask = torch.zeros(n, dtype=torch.float32)
        mask[len(prompt) - 1 : n - 1] = 1
        nested = lambda x: torch.nested.as_nested_tensor([x], layout=torch.jagged)
        data = TensorDict(
            dict(input_ids=nested(ids), position_ids=nested(torch.arange(n)), loss_mask=nested(mask)), batch_size=[1]
        )
        tu.assign_non_tensor(
            data,
            temperature=1.0,
            use_remove_padding=True,
            use_dynamic_bsz=False,
            micro_batch_size_per_gpu=1,
            return_model_output=True,
        )
        ref = torch.tensor(receipt["logprobs"], dtype=torch.float32)

        def record(output, phase, prompt=prompt, n=n, version=version, case=case, ref=ref):
            lp = output["model_output"]["log_probs"].values().detach().cpu()[len(prompt) - 1 : n - 1]
            assert lp.dtype == torch.float32, lp.dtype
            row = dict(
                dtype=str(lp.dtype),
                version=version,
                case=case,
                length=len(prompt),
                valid=ref.numel(),
                phase=phase,
                finite=bool(torch.isfinite(lp).all()),
                mismatch=int((lp.view(torch.int32) != ref.view(torch.int32)).sum()),
                max_abs=float((lp - ref).abs().max()),
                logprobs=lp.tolist(),
            )
            records.append(row)
            publish(run / f"result-rank{rank}.json", records)
            print("ONLINE_CHECK", rank, {k: v for k, v in row.items() if k != "logprobs"}, flush=True)
            assert row["finite"] and row["mismatch"] == 0, row

        with engine.eval_mode():
            output = engine.forward_backward_batch(data, loss_function=None, forward_only=True)
            record(output, "recompute")
        with engine.train_mode():
            engine.optimizer_zero_grad()
            output = engine.forward_backward_batch(data, loss_function=objective, forward_only=False)
            record(output, "gradient_forward")
            if version < config["steps"] and case == len(rollout["prompts"]) - 1:
                before = {
                    name: p.to_local().detach().clone()
                    for name, p in engine.module.named_parameters()
                    if "hc_head" in name
                }
                norm = engine.optimizer_step()
                engine.lr_scheduler.step()
                changed = sum(
                    int((p.to_local().detach() != before[name]).sum())
                    for name, p in engine.module.named_parameters()
                    if name in before
                )
                row = dict(
                    version=version + 1, phase="optimizer_step", grad_norm=float(norm), hc_head_elements_changed=changed
                )
                records.append(row)
                publish(run / f"result-rank{rank}.json", records)
                print("ONLINE_STEP", rank, row, flush=True)
                assert float(norm) > 0 and (rank >= 4 or changed > 0), row
    torch.distributed.barrier()
if rank == 0:
    publish(run / "training-complete.json", dict(steps=config["steps"]))
sync.finalize()
torch.distributed.destroy_process_group()

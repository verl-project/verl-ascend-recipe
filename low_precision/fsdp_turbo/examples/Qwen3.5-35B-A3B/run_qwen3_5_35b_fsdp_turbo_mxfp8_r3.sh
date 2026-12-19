#!/usr/bin/env bash
# Compare V2 native routing and R3 on a single eight-NPU node.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
launcher="$here/run_qwen3_5_35b_fsdp_turbo_mxfp8"
export VLLM_USE_V2_MODEL_RUNNER=1
export DEVICE=npu GEN_TP=1 EP_SIZE=8 FSDP_SIZE=8 SP_SIZE=1 NNODES=1 NDEVICES_PER_NODE=8
export INFER_BACKEND=vllm MXFP8=1 QUANT_MODE=ascend
args=("++ray_kwargs.ray_init.runtime_env.env_vars.VLLM_USE_V2_MODEL_RUNNER='1'")

case "${R3_PROFILE:-base}" in
    base)
        launcher+=".sh"
        export VAL_BEFORE_TRAIN=False TEST_FREQ=-1
        args+=(
            '++actor_rollout_ref.actor.fsdp_config.strategy=fsdp_turbo'
            '++actor_rollout_ref.ref.fsdp_config.strategy=fsdp_turbo'
            'actor_rollout_ref.rollout.data_parallel_size=8'
            'actor_rollout_ref.rollout.expert_parallel_size=8'
            'actor_rollout_ref.rollout.calculate_log_probs=True'
            'algorithm.rollout_correction.bypass_mode=False'
            "trainer.total_training_steps=${TOTAL_TRAINING_STEPS:-1}"
        )
        ;;
    optimized)
        launcher+="_optimized.sh"
        export MICRO_BATCH_MODE=static BYPASS_MODE=False
        export TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-1}
        ;;
    *) echo "R3_PROFILE must be base or optimized" >&2; exit 2 ;;
esac
[[ -f $launcher ]] || { echo "Missing launcher $launcher. See r3.md." >&2; exit 1; }

case "${ENABLE_R3:-0}" in
    0) ;;
    1)
        plan=actor_rollout_ref.actor.fsdp_config.turbo_config.rl_accelerate.router_replay_plan
        args+=(
            'actor_rollout_ref.rollout.enable_rollout_routing_replay=True'
            '++actor_rollout_ref.actor.fsdp_config.router_replay.mode=R3'
            "++$plan.apply_modules=['model.language_model.layers.{*}.mlp']"
            "++$plan.num_experts=256"
        )
        ;;
    *) echo "ENABLE_R3 must be 0 or 1" >&2; exit 2 ;;
esac
exec bash "$launcher" "${args[@]}" "$@"

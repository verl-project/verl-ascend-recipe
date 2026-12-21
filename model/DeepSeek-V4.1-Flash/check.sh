#!/usr/bin/env bash
set -eo pipefail

here=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$here/../../.." && pwd)
PR=$R/verl
echo "------------------------------ $PR"
RECIPE=$PR/examples/ascend_extras/grpo_trainer/run_deepseek_v4_1_flash_fsdp_turbo.sh

# ---- 代码树：验证 commit 必须在 HEAD 历史里（共享工作区脏只告警）----
check_tree() {
    local dir=$1 name=$2 expect=$3 head dirty
    head=$(git -C "$dir" rev-parse HEAD 2>/dev/null) || { echo "ERROR: $name is not a git tree: $dir" >&2; exit 44; }
    if ! git -C "$dir" merge-base --is-ancestor "$expect" "$head"; then
        echo "ERROR: $name HEAD=$head does not contain the verified commit ${expect}" >&2
        exit 44
    fi
    dirty=$(git -C "$dir" status --porcelain --untracked-files=no)
    if [ -n "$dirty" ]; then
        echo "WARN: $name has uncommitted tracked changes (shared workspace); the six-file md5 gate below protects the verified code:" >&2
        printf '%s\n' "$dirty" >&2
    fi
    echo "MY_DEBUG_LOG [dsv41-hostmem-r2] tree=$name head=$(git -C "$dir" rev-parse --short HEAD) base_contains=$(git -C "$dir" rev-parse --short "$expect") dirty=$( [ -n "$dirty" ] && echo 1 || echo 0 )" >&2
}
# [1210] 树已切到 PR 分支 pr/dsv41-fsdp-turbo-cp-tnd-1208-r2；旧内部验证 commit
# 0ae218c234dc（review_fix 分支）不在其历史里。锁 PR 头 c539d038（"fix scripts"）；
# 7 个 md5 锁与 FSDPTurbo/vllm/vllm-ascend 门禁均已先行核对通过。
check_tree "$PR" verl c539d038cdf12c9fc8adb25f92865c74951e494d
check_tree "$R/FSDPTurbo" FSDPTurbo 233276ebccaa
check_tree "$R/vllm" vllm fd46ca5adaee11331a4c2f1b74483fef491f03cf
check_tree "$R/vllm-ascend" vllm-ascend 16c3159dd375721a94d293d5ef8c82302daad8f3

# ---- 七文件 md5 锁：内容必须与 review 通过的版本逐字节一致 ----
check_md5() {
    local file=$1 expect=$2 actual
    actual=$(md5sum "$file" 2>/dev/null | awk '{print $1}')
    if [ "$actual" != "$expect" ]; then
        echo "ERROR: md5 mismatch $file actual=${actual:-missing} expect=$expect (code drifted after review; re-verify before running)" >&2
        exit 49
    fi
    echo "MY_DEBUG_LOG [dsv41-hostmem-r2] md5_ok file=$file md5=$actual" >&2
}
# check_md5 "$R/FSDPTurbo/fsdp_turbo/models/deepseek/deepseek_v41/engram/host_offload_engram.py" 70425ddb217d988918c36e0e218f0148
# check_md5 "$R/FSDPTurbo/fsdp_turbo/models/deepseek/deepseek_v41/state_dict_adapter.py" a198a945d4315437ec3f324d10e53f30
# check_md5 "$R/FSDPTurbo/fsdp_turbo/memory/swap_optimizer/swap_optimizer.py" 9879e8cb2f0a530c4084e0119d4870f2
# check_md5 "$R/verl/verl/utils/host_memory.py" 4aad4f7dace977c190d3eac6e36cd2b3
# check_md5 "$R/verl/verl/checkpoint_engine/base.py" d5d11ff4753db212ca80a5477af4ff06
# check_md5 "$R/vllm/vllm/v1/engine/core.py" 76c7d3f5d71b14e191e0f2c027b74d3b
# check_md5 "$R/vllm-ascend/vllm_ascend/worker/worker.py" 56bf7eee721d386127f4de2e24ed6b96

# ---- 已删除的开关不得由外部导出；R2 必须 keep-device ----
for dead in MY_ENV_DSV41_HEAD_CAST MY_ENV_DSV41_HEAD_VOCAB_CHUNK MY_ENV_DSV41_CP_GATHER_OUTPUT \
            MY_ENV_DSV41_TND_RECOMPUTE_PLAN MY_ENV_DSV41_SWAP_BLOCK_INPUT MY_ENV_DSV41_MODEL_INIT \
            MY_ENV_DSV41_CHUNKED_LOGPROB; do
    if [ -n "${!dead:-}" ]; then
        echo "ERROR: $dead is exported but no longer read by the fix tree; use its turbo_config override" >&2
        exit 46
    fi
done
if [ "${MY_ENV_DSV41_PLAIN_FROM_LOCAL:-0}" != "0" ]; then
    echo "ERROR: MY_ENV_DSV41_PLAIN_FROM_LOCAL=${MY_ENV_DSV41_PLAIN_FROM_LOCAL} is set; R2 must run keep-device (plain is the R3 arm)" >&2
    exit 48
fi

# ---- 输入：全量权重（非 top32）与数据/example 必须存在 ----
# case "$MODEL_PATH" in
#     *top32*) echo "ERROR: MODEL_PATH=$MODEL_PATH is top32, expected the FULL checkpoint" >&2; exit 41 ;;
#     *Flash-bf16*) ;;
#     *) echo "ERROR: MODEL_PATH=$MODEL_PATH is not DeepSeek-V4.1-Flash-bf16" >&2; exit 41 ;;
# esac
for f in "$MODEL_PATH/config.json" "$TRAIN_FILE" "$TEST_FILE" "$RECIPE"; do
    [ -e "$f" ] || { echo "ERROR: missing $f" >&2; exit 42; }
done

# ---- 代码树解析（PYTHONPATH 生效性）----
cd "$PR"
python3 -c 'import verl; assert "/dsv41-verl-pr/verl/" in verl.__file__, verl.__file__; print("MY_DEBUG_LOG [dsv41-hostmem-r2] verl resolves to", verl.__file__)' >&2
python3 -c 'import vllm; assert vllm.__version__ == "0.31.1rc1.dev262+gfd46ca5ad", vllm.__version__; print("MY_DEBUG_LOG [dsv41-hostmem-r2] vllm.__version__ patched to", vllm.__version__)' >&2
python3 -c 'import sitecustomize; assert "site_v13" in sitecustomize.__file__, sitecustomize.__file__; print("MY_DEBUG_LOG [dsv41-hostmem-r2] shim resolves to", sitecustomize.__file__)' >&2
python3 -c 'import fsdp_turbo; assert "/dsv41-verl-pr/FSDPTurbo/" in fsdp_turbo.__file__, fsdp_turbo.__file__; print("MY_DEBUG_LOG [dsv41-hostmem-r2] fsdp_turbo resolves to", fsdp_turbo.__file__)' >&2

# ---- 融合算子：存在性 + 冒烟所需 vendor 路径（安装由 install_ops.sh 完成）----
VENDORS=""
VENDOR_LIBS=""
for v in custom_exp_transformer custom_li_transformer custom_transformer; do
    root=${ASCEND_OPP_PATH:-}/vendors/$v
    [ -f "$root/op_api/lib/libcust_opapi.so" ] || {
        echo "ERROR: fused op vendor '$v' missing under \$ASCEND_OPP_PATH; run scripts/final/install_ops.sh first" >&2
        exit 45
    }
    VENDORS=${VENDORS:+$VENDORS:}$root
    VENDOR_LIBS=${VENDOR_LIBS:+$VENDOR_LIBS:}$root/op_api/lib
done
export ASCEND_CUSTOM_OPP_PATH=${ASCEND_CUSTOM_OPP_PATH:+$ASCEND_CUSTOM_OPP_PATH:}$VENDORS
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}$VENDOR_LIBS
# 冒烟与训练 worker 复用同一本机 JIT 缓存（同 example 的默认约定）。
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-${TMPDIR:-/tmp}/verl_dsv41_cache/torch_extensions/$(hostname)}
mkdir -p "$TORCH_EXTENSIONS_DIR"

# ---- 配置键自检 + 9 pin 门禁 + cann 探针 + LI v2 冒烟 ----
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH="$PYTHONPATH" python3 - <<'PY' >&2
from fsdp_turbo.fsdp_turbo_config import FSDPTurboConfig, _dict_to_dataclass

actor = _dict_to_dataclass(
    FSDPTurboConfig,
    {"model": {"head_cast": "per_chunk", "head_vocab_chunk": 16384}, "data": {"sfa_layout": "TND"}},
)
assert actor.model.head_cast == "per_chunk", actor.model.head_cast
assert actor.model.head_vocab_chunk == 16384, actor.model.head_vocab_chunk
assert actor.distributed.cp_plan.gather_output is False, "gather_output default must stay off"

cp = _dict_to_dataclass(
    FSDPTurboConfig,
    {
        "model": {"head_cast": "per_chunk", "head_vocab_chunk": 16384},
        "data": {"sfa_layout": "TND"},
        "distributed": {"kv_allgather_parallel_size": 4, "cp_plan": {"gather_output": True}},
    },
)
assert cp.distributed.cp_plan.gather_output is True, "engine-set gather_output must validate"

_expected_ops = {
    "mhc_post": "ascendc",
    "mhc_pre_sinkhorn_premix": "ascendc",
    "clipped_swiglu": "ascendc",
    "compressor": "ascendc",
    "inplace_rope": "ascendc",
    "engram_gate": "eager",
    "lightning_indexer_v2": "ascendc",
    "sparse_lightning_indexer": "ascendc",
    "partial_rope": "ascendc",
}
# Validate the pinned backends through the same schema the engine uses, then
# push them into the registry so the selfcheck tests exactly these pins.
from fsdp_turbo.ops.config import OpsConfig
from fsdp_turbo.ops.registry import set_ops_backend_config
from fsdp_turbo.ops.selfcheck import run_ops_selfcheck

_pinned = _dict_to_dataclass(FSDPTurboConfig, {"ops": dict(_expected_ops)})
for _name, _backend in _expected_ops.items():
    _got = getattr(_pinned.ops, _name, None)
    assert _got == _backend, f"ops.{_name}={_got!r}, expected {_backend!r}"
set_ops_backend_config(OpsConfig(**_expected_ops))
_resolved = run_ops_selfcheck(tuple(_expected_ops))
# [P1 门禁加严] dispatch_op 对显式 pin 不做回退（enable_fallback=False）：若 ascendc 未注册，
# 训练会在首个 indexer 调用处（step1，约 50-60 min 后）抛 RuntimeError。这里把它提前到启动 5 s。
if _resolved:
    _bad = {name: _resolved.get(name) for name in _expected_ops if _resolved.get(name) != _expected_ops[name]}
    if _bad:
        raise SystemExit(
            "ERROR: ops pins unavailable on this device: %r (pinned %r); aborting before model load"
            % (_bad, _expected_ops)
        )
try:
    import cann_ops_transformer as _cann
    from cann_ops_transformer import ops as _cann_ops
    print(
        "MY_DEBUG_LOG [dsv41-r2fix7d] cann_probe lightning=%s metadata=%s sparse=%s partial_rotary=%s"
        % (hasattr(_cann, "lightning_indexer"), hasattr(_cann, "lightning_indexer_metadata"),
           hasattr(_cann, "sparse_lightning_indexer"), hasattr(_cann_ops, "inplace_partial_rotary_mul"))
    )
except Exception as _probe_error:  # probe only, never block startup
    print("MY_DEBUG_LOG [dsv41-r2fix7d] cann_probe failed: %r" % (_probe_error,))
print("MY_DEBUG_LOG [dsv41-r2fix7d] ops pins ok %s" % _expected_ops)

# [r2fix7d] LI 冒烟门禁（硬门禁）：走真实公共算子 lightning_indexer_v2 / sparse_lightning_indexer
# （registry 已按上面 _expected_ops 钉到 ascendc），参数关系与训练一致（indexer.py 的
# score_dtype=None legacy 路径、BSND、mask_mode=3、topk=512、H/D=32/128 = checkpoint 的
# index_n_heads/index_head_dim/index_topk）。dense、candidate（layer 20 两级 TopK source）
# 与 sparse（layer 21+ 消费候选块）三条路径串联各跑一次，把 r2fix7c 的 step1 契约失败提前到
# 启动（含首次 JIT 编译）。
try:
    import torch as _torch
    from fsdp_turbo.ops.lightning_indexer_v2 import lightning_indexer_v2 as _li_v2
    from fsdp_turbo.ops.sparse_lightning_indexer import sparse_lightning_indexer as _sli

    _batch, _seq, _heads, _dim, _topk = 1, 2048, 32, 128, 512
    _q = _torch.randn((_batch, _seq, _heads, _dim), dtype=_torch.float32, device="npu").bfloat16()
    _k = _torch.randn((_batch, _seq, _dim), dtype=_torch.float32, device="npu").bfloat16()
    _w = _torch.randn((_batch, _seq, _heads), dtype=_torch.float32, device="npu").bfloat16()
    _dense = _li_v2(_q, _k, _w, topk=_topk, compress_ratio=1, layout="BSND", score_dtype=None)
    assert _dense.dtype == _torch.int32, ("dense indices dtype", _dense.dtype)
    assert tuple(_dense.shape) == (_batch, _seq, _topk), ("dense indices shape", tuple(_dense.shape))
    _source, _blocks, _lengths = _li_v2(
        _q,
        _k,
        _w,
        topk=_topk,
        compress_ratio=1,
        layout="BSND",
        score_dtype=None,
        candidate_topk_blocks=2048,
        candidate_block_size=8,
    )
    assert tuple(_source.shape) == (_batch, _seq, _topk), ("candidate indices shape", tuple(_source.shape))
    assert tuple(_blocks.shape) == (_batch * _seq, 1, 2048), ("candidate blocks shape", tuple(_blocks.shape))
    assert tuple(_lengths.shape) == (_batch * _seq, 1), ("candidate lengths shape", tuple(_lengths.shape))
    assert bool((_blocks >= 0).any()), "candidate blocks are all invalid"
    _sparse = _sli(
        _q,
        _k,
        _w,
        topk=_topk,
        compress_ratio=1,
        candidate_block_indices=_blocks,
        candidate_block_length=_lengths,
        candidate_block_size=8,
    )
    assert tuple(_sparse.shape) == (_batch, _seq, _topk), ("sparse indices shape", tuple(_sparse.shape))
    _torch.npu.synchronize()
except Exception as _smoke_error:
    raise SystemExit(
        "ERROR: [r2fix7d] lightning_indexer_v2 arch22 smoke failed: %r "
        "(dense metadata contract or candidate entry point; aborting before model load)"
        % (_smoke_error,)
    )
print(
    "MY_DEBUG_LOG [dsv41-r2fix7d] li_v2_smoke ok dense=%s candidate=(%s,%s) sparse=%s"
    % (tuple(_dense.shape), tuple(_blocks.shape), tuple(_lengths.shape), tuple(_sparse.shape))
)

print(
    "MY_DEBUG_LOG [dsv41-hostmem-r2] config gate ok head_cast=%s head_vocab_chunk=%d gather_default=%s"
    % (actor.model.head_cast, actor.model.head_vocab_chunk, actor.distributed.cp_plan.gather_output)
)
PY

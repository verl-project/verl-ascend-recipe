# HunYuan4 Preview RL training on Ascend

This recipe runs GRPO on the 78-layer HunYuan4 Preview checkpoint pruned to 32 routed experts per MoE layer. It uses top-8 routing and one shared expert. Only routed expert weights are trainable. The reference topology is two Ascend A3 nodes with 16 logical NPUs each.

## Required `verl` version

[REQUIRED_VERL.txt](REQUIRED_VERL.txt) pins the public core revision for the repository installer. For this recipe, use the internal integration image below. It supplies the additional HY4 and Ray worker APIs on top of that source lineage.

## Environment and patches

The build starts from the internal Linux/arm64 integration image `hunyuan4-preview-ascend:deps-v19`. It includes CANN 9.2.0, Python 3.12.13, torch 2.10.0, torch_npu 2.10.0.post5.dev20260824, Ray 2.48.0, Transformers 5.5.4 and editable framework sources under `/workspace`. Upstream revisions below identify the source lineage. The integration checkout also includes the HY4 model and distributed-rollout APIs. The Dockerfile checks the exact preimages in [baseline.sha256](baseline.sha256) before applying patches.

| Patch | Source lineage | Why it is needed |
| --- | --- | --- |
| [verl.patch](patch/verl.patch) | See [REQUIRED_VERL.txt](REQUIRED_VERL.txt) | Freeze routed-expert-only training parameters before DDP wraps the model, detach minibatch outputs, guard disabled replay, own deferred IPC weights before acknowledgement, and wait for every DP scheduler before sleeping. |
| [mindspeed-bridge.patch](patch/mindspeed-bridge.patch) | MindSpeed-Bridge HY4 integration based on PR 110 | Preserve iHC channels and FP32 residuals across pipeline stages, apply KV normalization on the absorbed path, supply the missing sparse-attention sink gradient, and construct shared experts with the correct activation clamp. The sink correction covers CP1 and equal query/key sequence lengths. |
| [vllm.patch](patch/vllm.patch) | vLLM 0.23.0 HY4 integration, upstream reference `f4eccdadefc6501fafeb1a0bf7f171ff24f984b0` | Load per-TP attention sinks, match rollout iHC precision, construct the piecewise-compiled model using the real compiler, and preserve the original graph-visible ND MoE storage across weight reloads. |
| [megatron-lm.patch](patch/megatron-lm.patch) | Megatron-LM `ba7b5ebce12af60627a80985792a1449ce45f46c` | Handle ranks with an empty distributed optimizer during chain step synchronization, checkpoint save, sharding and load. A stub keeps its chain position. |

### Private vllm-ascend dependency

The HY4-compatible vllm-ascend backend is private. The internal dependency image supplies the `0.1.dev4073+g5af302bb6` integration with its A3 native operators and additional fixes for sampler logprobs, sparse flash attention, MLA output precision, and graph/allocator sleep and wake. Obtain the image through your authorized internal distribution channel. Building from public PyPI or the upstream reference alone does not provide these components. The final image uses graph recapture on wake. The public recipe contains the vLLM-core patch and no private backend implementation.

## Load or build the image

The internal Docker archive provides both the dependency tag and the runnable tag. Load it on each training host and use the same runnable image on both nodes.

```bash
docker load -i hunyuan4-preview-rl-ascend.tar
docker image inspect hunyuan4-preview-ascend:rl-v19 --format '{{.Os}}/{{.Architecture}}'
```

To rebuild the recipe layer from this directory after loading the archive:

```bash
docker build --network=none --build-arg HY4_RUNTIME_IMAGE=hunyuan4-preview-ascend:deps-v19 \
    -t hunyuan4-preview-ascend:rl-v19 .
```

## Launch GRPO

Use a dedicated container on each node with an A3-compatible host driver, all 16 logical NPUs assigned to that job, node-to-node Ray and HCCL connectivity, shared memory for Ray, and sufficient host RAM for optimizer offload. Mount the model, input parquet files and a fresh output directory at identical paths. Model weights and data are supplied by the operator. The historical data consisted of 480 two-shot GSM8K training examples and 64 held-out examples. Each row needs the verl prompt, data source `gsm8k`, and the numeric ground truth consumed by the bundled reward.

In the head container, set `HEAD_IP` and `WORKER_IP` to peer-routable addresses. Choose the same available `RAY_PORT` in both containers. Start the head before the worker.

```bash
cd /opt/hunyuan4-preview
NODE_IP="$HEAD_IP" NODE_RANK=0 bash examples/start_ray.sh
```

In the worker container, export both addresses and the same port:

```bash
cd /opt/hunyuan4-preview
NODE_IP="$WORKER_IP" NODE_RANK=1 bash examples/start_ray.sh
```

In a second shell in the head container:

```bash
cd /opt/hunyuan4-preview
export RAY_ADDRESS="$HEAD_IP:${RAY_PORT:-6379}"
export MODEL_PATH=/models/hunyuan4-preview-top32
export TRAIN_FILE=/data/train.parquet VAL_FILE=/data/dev.parquet
export OUTPUT_DIR=/outputs/hy4-run-01
source examples/network_env.sh "$WORKER_IP"
bash examples/run_grpo.sh
```

The actor uses TP8/PP4/EP4 with 17/20/20/21 transformer layers, optimizer offload and FP32 main gradients. Rollout uses TP8/DP4/EP32, piecewise graph sizes 32/48/64/96, and up to 96 concurrent sequences. One update uses 48 prompts and eight samples per prompt at temperature 1.0, with 7,168 prompt tokens and up to 1,024 response tokens. The learning rate is 1.4e-6. The default configuration starts a fresh 100-update run and saves every 50 updates.

The historical V19 run recorded 51 updates before a Ray worker exited under host memory pressure. That run used the handover environment. Distributed training and checkpoint restore on the repackaged image still require hardware validation.

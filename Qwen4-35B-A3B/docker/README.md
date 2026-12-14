# Qwen4-35B-A3B · Ascend 950 RL 镜像

适用环境为 **Linux ARM64、Ascend 950DT（A5）单机 8 卡、openEuler 24.03 LTS SP4**。镜像面向 DAPO-Math-17K 上的 GRPO 训练，使用 FSDPTurbo 训练和 vLLM-Ascend 推理。

| 交付项 | 名称 |
| --- | --- |
| Dockerfile | [Dockerfile.qwen4_35b_a3b.950.openeuler24.03.rl](Dockerfile.qwen4_35b_a3b.950.openeuler24.03.rl) |
| 镜像标签 | `qwen4_35b_a3b-950-openeuler24.03-rl` |
| 本地镜像名示例 | `verl-ascend-recipe:qwen4_35b_a3b-950-openeuler24.03-rl` |

## A5 验证结果

使用本目录的 Dockerfile 构建镜像后，在全新容器中运行 3 步 DAPO GRPO。仅挂载设备、驱动、输入和独立的本地输出目录。四仓均从镜像内的 `/opt/qwen4` 加载，运行前没有补装依赖或挂载原开发环境的源码与编译缓存。

| 训练步 | 整步耗时（秒） | 吞吐（tokens/s/卡） | 有效回答 token | rollout 与 old 差异数 | old 与 update 差异数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 586.83 | 32.01 | 137,534 | 0 | 0 |
| 2 | 239.51 | 87.00 | 153,610 | 0 | 0 |
| 3 | 238.07 | 86.47 | 153,137 | 0 | 0 |

[逐位复核](../docs/zero_mismatch.md)覆盖 240 个回答，两组 FP32 log-prob 各比较 444,281 个有效 token，最大绝对误差均为 0。训练和独立复核均正常退出。排除首步后，后两步平均耗时 238.79 秒，按有效 prompt 和回答总 token 数计算的区间吞吐为 86.73 tokens/s/卡。该短跑用于验证生成、更新和权重同步，未运行 AIME 评测。

镜像沿用 [recipe 提交 745d2df](https://github.com/xssty123/verl-ascend-recipe/tree/745d2dfab0be00703f40dab97ec41861cb2b3385/Qwen4-35B-A3B) 的四仓补丁和 Python TextGR 实现。[197 步长跑](../README.md#a5-实测结果)使用手工安装环境。两次实测的四仓 Git 树一致。下文的镜像标签用于本地构建，未发布预构建镜像。

## 构建镜像

使用 ARM64 Linux 构建机。进入 `verl-ascend-recipe` 仓库根目录后执行以下命令。构建上下文必须是 **`Qwen4-35B-A3B/`**，其中包含 [install.sh](../install.sh)、[runtime.py](../runtime.py)、[四仓补丁](../patch/)及[训练示例](../examples/run_qwen4_35b_a3b_fsdp_turbo.sh)。

```bash
cd Qwen4-35B-A3B || exit 1
export IMAGE=verl-ascend-recipe:qwen4_35b_a3b-950-openeuler24.03-rl
docker build \
    -f docker/Dockerfile.qwen4_35b_a3b.950.openeuler24.03.rl \
    --build-arg MAX_JOBS=6 \
    --build-arg CARGO_BUILD_JOBS=4 \
    -t "$IMAGE" .
```

Dockerfile 固定了 [Quay A5 基础镜像的 ARM64 摘要](../docs/images.md#镜像里的依赖)，四仓提交和预期 Git 树见 [REQUIRED_VERL.txt](../REQUIRED_VERL.txt)。

需要访问 Quay、GitHub、GitCode、openEuler、华为云 PyPI 和算子下载源。可用 `--build-arg PIP_INDEX_URL=...` 指定包源。若 GitHub 受限，可用 `--build-arg GITHUB_BASE=...` 指定受信任的 GitHub 镜像前缀，替换 Git URL 中的 `https://github.com`。构建参数中不要放凭据。基础镜像和 Git 提交均有固定摘要或版本校验。Git 浅克隆生成的开发版包号可能与完整历史不同，核对源码时请以提交和补丁树为准。

## 镜像内容

| 组件 | 本次安装基线 |
| --- | --- |
| Python / CANN | `3.12.13` / `9.3.0.P253` |
| torch / torch-npu / triton-ascend | `2.10.0+cpu` / `2.10.0.post7` / `3.6.0.post2` |
| flash-linear-attention-npu-a5 / flash-attn-npu | `26.11.0.dev20261126+7b0b1b7` / `0.6.0` |
| Transformers / kernels / NumPy | `5.26.0` / `0.19.1` / `2.5.5` |
| Ray / TransferQueue / tensordict / torchdata | `2.48.0` / `0.1.12` / `0.10.0` / `0.11.0` |
| PyArrow / PyAV / TensorBoard | `24.0.0` / `18.1.1` / `2.22.0` |
| TorchCodec | `v0.10.0` 源码编译 CPU 版，实测 FFmpeg `6.1.1` |

构建顺序为 **vLLM → vLLM-Ascend → verl → FSDPTurbo**。vLLM 使用 `VLLM_TARGET_DEVICE=empty`，vLLM-Ascend 按 `ascend950dt_9582` 编译，catlass 固定到 `41bf90da`。构建时 `VLLM_BATCH_INVARIANT=1`，训练时为 `0`。推理侧构建副本位于 `/opt/qwen4/build`，与运行源码使用相同的补丁树。可编辑安装和软链接依赖这些目录。

原始镜像的 Transformers 5.19.0 缺少 `qwen4_moe`，本次采用 5.26.0。实测的 Transformers 和 NumPy 与部分包的版本声明有冲突，两套环境的 `pip check` 均返回非零。安装细节见[版本差异与排查](../docs/images.md#版本差异与排查)。镜像内 `/opt/qwen4/packages.json` 记录构建时解析出的包版本。

## 启动容器

**建议将 `OUTPUT_DIR` 设在宿主机本地 SSD 或 NVMe 上。** [启动脚本](../examples/run_qwen4_35b_a3b_fsdp_turbo.sh)会在每次运行目录下创建 `tmp/`，供 Ray 和临时文件使用。第一次将输出目录挂到 NFS 时，首步 rollout 中 Triton 清理临时目录出现 `OSError: [Errno 39] Directory not empty`，随后推理引擎退出。使用同一镜像和训练参数，将输出切换至本地 NVMe 后完成了上述 3 步。可在训练结束后再将需要保留的文件归档至共享盘。

在允许使用特权容器、host 网络和 host IPC 的专用节点上执行。先确认设备 0–7 空闲、宿主机 `/dev/shm` 空间充足。将 `INPUT_DIR` 换成存放权重和数据集的绝对路径。容器内 `/inputs` 只读，`/opt/qwen4/runs` 将日志、评测结果和证据写回宿主机。不要用宿主机目录覆盖整个 `/opt/qwen4`。

```bash
export IMAGE=verl-ascend-recipe:qwen4_35b_a3b-950-openeuler24.03-rl
INPUT_DIR=/path/to/inputs
# 按实际挂载点选择本地磁盘。实测节点的 /var/tmp 位于本地 NVMe。
OUTPUT_DIR=/var/tmp/qwen4-rl-runs
npu-smi info
df -h /dev/shm
(
    set -e
    test -d "$INPUT_DIR"
    umask 077
    mkdir -p "$OUTPUT_DIR"
    df -hT "$OUTPUT_DIR"
    devices=()
    for dev in /dev/davinci{0..7} /dev/davinci_manager /dev/hisi_hdc /dev/uburma /dev/ummu; do
        test -e "$dev" || { echo "Missing device: $dev" >&2; exit 1; }
        devices+=(--device="$dev")
    done
    driver=()
    for path in /etc/ascend_install.info /etc/hccn.conf /usr/bin/msnpureport \
        /usr/local/{bin,sbin}/npu-smi /usr/local/Ascend/driver /usr/local/dcmi \
        /usr/lib64/libnl{,-genl}-3.so.200 /usr/lib64/urma \
        /usr/lib64/liburma{,_common}.so* /usr/lib64/libummu.so.* /dev/log; do
        if [[ -e "$path" ]]; then driver+=(-v "$path:$path"); fi
    done
    docker run -dit --name qwen4-rl-950 --restart unless-stopped \
        --net=host --shm-size 720g --privileged --ipc=host \
        "${devices[@]}" "${driver[@]}" \
        -v "$INPUT_DIR:/inputs:ro" -v "$OUTPUT_DIR:/opt/qwen4/runs" \
        -e LD_LIBRARY_PATH="/usr/lib64:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:/usr/lib/aarch64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
        --entrypoint /bin/bash "$IMAGE"
)
docker exec -it qwen4-rl-950 bash
```

## 运行 GRPO

在容器内执行。`activate.sh` 由 Dockerfile 生成，负责加载 CANN、ATB、虚拟环境和四仓源码。每个新 shell 都需重新激活。首次使用容器时，`runtime.py verify` 在实际设备上生成训练脚本需要的 `/opt/qwen4/environment.json`，更换设备或环境后应重新生成。

```bash
source /opt/qwen4/activate.sh
python3 "$RECIPE_DIR/runtime.py" verify

export MODEL_PATH=/inputs/Qwen4-35B-A3B
export TRAIN_FILE=/inputs/dapo-math-17k/train.jsonl
export TEST_FILE=/inputs/AIME2025/test.parquet

MODE=exact TOTAL_TRAINING_STEPS=3 FAIL_ON_NONZERO=0 bash "$RUN"
```

模型需包含完整 PLE 权重，数据字段见[准备权重与数据](../README.md#3-准备权重与数据)。默认 FSDP/EP/VP 均为 8，rollout TP=4，每步 16 条 prompt，每条采样 5 次，长度上限为 1024/2048，actor KL loss 系数为 0.01。

`MODE=exact` 采集并复核两组 FP32 log-prob，`MODE=train` 关闭证据采集。证据可能包含输入 token 和部分模型参数，请限制输出目录的访问权限。默认不保存 checkpoint，不自动恢复训练。周期评测参数见[启动训练](../README.md#4-启动训练)。

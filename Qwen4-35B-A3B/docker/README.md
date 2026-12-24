# 在 Ascend 950DT 上构建并运行 Qwen4 RL 镜像

适用于 Linux ARM64 单机 8 卡。使用 [Dockerfile](Dockerfile.qwen4_35b_a3b.950.openeuler24.03.rl) 从 A5 openEuler 基础镜像构建本地 RL 镜像，内置打过补丁的四仓、原生扩展和训练环境。下文的 RL 标签仅供本地构建，Quay 提供的是基础推理镜像。

## 构建镜像

在包含本示例的仓库根目录执行。构建上下文为 `Qwen4-35B-A3B/`。请使用支持 heredoc 的 Docker BuildKit。需要访问 Quay、GitHub、GitCode、openEuler、Python 包源和算子下载源。

```bash
cd Qwen4-35B-A3B || exit 1
export IMAGE=verl-ascend-recipe:qwen4_35b_a3b-950-openeuler24.03-rl
DOCKER_BUILDKIT=1 docker build \
    -f docker/Dockerfile.qwen4_35b_a3b.950.openeuler24.03.rl \
    --build-arg MAX_JOBS=6 \
    --build-arg CARGO_BUILD_JOBS=4 \
    -t "$IMAGE" .
```

Dockerfile 按 [REQUIRED_VERL.txt](../REQUIRED_VERL.txt) 拉取四仓的固定提交，应用补丁并校验 Git 树，然后依次安装 vLLM、vLLM-Ascend、verl、FSDPTurbo。Python TextGR 分块实现随 vLLM-Ascend 补丁安装。

如需替换包源或 GitHub 下载地址，可传入 `--build-arg PIP_INDEX_URL=...` 或 `--build-arg GITHUB_BASE=...`，请使用可信源且不要在参数中写入凭据。

## 启动容器

建议把 `OUTPUT_DIR` 放在宿主机本地 SSD 或 NVMe 上。Ray 和 Triton 使用运行目录下的临时文件。实测在 NFS 上遇到过 Triton 清理目录失败并导致推理引擎退出，切换至本地 NVMe 后通过。

在允许使用特权容器、host 网络和 host IPC 的专用节点上执行。先确认设备 0–7 空闲、宿主机 `/dev/shm` 空间充足。将 `INPUT_DIR` 换成存放权重和数据集的绝对路径。容器内 `/inputs` 只读，`/opt/qwen4/runs` 将日志和评测结果写回宿主机。不要用宿主机目录覆盖整个 `/opt/qwen4`。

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

进入容器后确认[权重与数据路径](../README.md#准备权重与数据)，在新的 shell 中执行以下两条命令。启动脚本会加载 ATB 和 Python 环境，并在启动 Ray 前检查 NPU、四仓导入路径及算子。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash /opt/qwen4/recipe/examples/run_qwen4_35b_a3b_fsdp_turbo.sh
```

默认执行 10 步 GRPO。调整训练步数和评测频率请参阅[启动训练](../README.md#启动训练)。

## 基础镜像与版本

| 设备 | Quay 基础镜像 | 多架构索引摘要 |
| --- | --- | --- |
| A5 | `quay.io/ascend/vllm-ascend:qwen4-35b-a3b-a5-openeuler` | `sha256:942b9d0f23ada4758f4fc2687c4684c72493d70c9872ab9d40013f32fce3410d` |
| A3 | `quay.io/ascend/vllm-ascend:qwen4-35b-a3b-a3-openeuler` | `sha256:cafa8e559367fcee1ff0878ef80cc7da8064e259f8e8c998a27c3e94d23fadb8` |

两款基础镜像均提供 ARM64 和 AMD64 构建。Dockerfile 固定 A5 ARM64 manifest，`SOC_VERSION=ascend950dt_9582`，不适用于直接替换成 A3 标签。容器内可查阅 `/usr/share/vllm-ascend/build-info.json` 和 RL 镜像的 `/opt/qwen4/packages.json`。

| 组件 | 本次安装基线 |
| --- | --- |
| Python / CANN | `3.12.13` / `9.3.0.P253` |
| torch / torch-npu / triton-ascend | `2.10.0+cpu` / `2.10.0.post7` / `3.6.0.post2` |
| flash-linear-attention-npu-a5 / flash-attn-npu | `26.11.0.dev20261126+7b0b1b7` / `0.6.0` |
| Transformers / kernels / NumPy | `5.26.0` / `0.19.1` / `2.5.5` |
| Ray / TransferQueue / tensordict / torchdata | `2.48.0` / `0.1.12` / `0.10.0` / `0.11.0` |
| PyArrow / PyAV / TensorBoard | `24.0.0` / `18.1.1` / `2.22.0` |
| TorchCodec | `v0.10.0` 源码编译 CPU 版，实测 FFmpeg `6.1.1` |

A5 基础镜像的 Transformers 5.19.0 缺少 `qwen4_moe`，因此先安装 5.26.0，再补装训练依赖。保留镜像的 triton-ascend 3.6.0.post2，直接安装 verl 原始 `requirements-npu.txt` 会要求 3.2.2。实测的 Transformers 和 NumPy 与部分依赖声明冲突，`pip check` 仍会返回非零。

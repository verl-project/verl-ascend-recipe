# 在 Ascend 950DT 上构建并运行 Qwen4 RL 镜像

适用于 Linux ARM64 单机 8 卡。使用 [Dockerfile](Dockerfile.qwen4_35b_a3b.950.openeuler24.03.rl) 从 A5 openEuler 基础镜像构建本地 RL 镜像，内置打过补丁的四仓、原生扩展和训练环境。下文的 RL 标签仅供本地构建，Quay 提供的是基础推理镜像。

## 构建镜像

从仓库根目录执行。构建上下文为 `Qwen4-35B-A3B/`。需要访问 Quay、GitHub、GitCode、openEuler、Python 包源和算子下载源。

```bash
cd Qwen4-35B-A3B || exit 1
export IMAGE=verl-ascend-recipe:qwen4_35b_a3b-950-openeuler24.03-rl
docker build \
    -f docker/Dockerfile.qwen4_35b_a3b.950.openeuler24.03.rl \
    --build-arg MAX_JOBS=6 \
    --build-arg CARGO_BUILD_JOBS=4 \
    -t "$IMAGE" .
```

四仓基线和补丁树见 [REQUIRED_VERL.txt](../REQUIRED_VERL.txt)。如需替换包源或 GitHub 下载地址，可传入 `--build-arg PIP_INDEX_URL=...` 或 `--build-arg GITHUB_BASE=...`，请使用可信源且不要在参数中写入凭据。

## 启动容器

建议把 `OUTPUT_DIR` 放在宿主机本地 SSD 或 NVMe 上。Ray 和 Triton 使用运行目录下的临时文件。实测在 NFS 上遇到过 Triton 清理目录失败并导致推理引擎退出，切换至本地 NVMe 后通过。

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

进入容器后按 [启动训练](../README.md#启动训练) 激活环境、完成自检并运行 GRPO。每次打开新 shell 都需执行 `source /opt/qwen4/activate.sh`。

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

## 手工安装

如果已准备好匹配的原生扩展、训练依赖、CANN 和 ATB，可复用当前 Python 环境。从仓库根目录执行以下命令，使用新的工作目录。执行安装脚本前请勿加载本目录的 `setup/env.sh`。

```bash
export RECIPE_DIR="$PWD/Qwen4-35B-A3B"
export WORKSPACE_DIR="$HOME/q4-work"
bash "$RECIPE_DIR/setup/install.sh"
export RUN="$RECIPE_DIR/examples/run_qwen4_35b_a3b_fsdp_turbo.sh"
```

如果从原始 A5 推理镜像开始，请跳过以上命令，使用下方完整流程。

<details>
<summary>从 A5 基础推理镜像手工安装四仓</summary>

在仓库根目录使用上面的[启动容器命令](#启动容器)，先做以下替换。

- 将 `IMAGE` 设为 `quay.io/ascend/vllm-ascend:qwen4-35b-a3b-a5-openeuler`，将容器名改成未使用的名称。
- 保留设备、驱动和 `/inputs`，把输出挂载替换为 `-v "$OUTPUT_DIR:/work"`，另加 `-v "$PWD:/recipe:ro"`。

以下操作在同一容器内依次执行。

**1. 加载环境并应用补丁**

```bash
export RECIPE_DIR=/recipe/Qwen4-35B-A3B
export WORKSPACE_DIR=/work/q4-6645
export BUILD_DIR=/work/q4-build
export Q4_ENV=/opt/qwen4
mkdir -p "$WORKSPACE_DIR" "$Q4_ENV/cache"
cd /work
source /usr/local/Ascend/ascend-toolkit/set_env.sh
ir=/usr/local/Ascend/cann-9.3.0/share/info/ascendnpu-ir/bin/set_env.sh
if [[ -f "$ir" ]]; then source "$ir"; fi
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1
export LD_LIBRARY_PATH="/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export XDG_CACHE_HOME="$Q4_ENV/cache" HF_HOME="$Q4_ENV/cache/hf"
export PIP_CACHE_DIR="$Q4_ENV/cache/pip" TORCH_EXTENSIONS_DIR="$Q4_ENV/cache/torch"
export MAX_JOBS=6 CMAKE_BUILD_PARALLEL_LEVEL=6 CARGO_BUILD_JOBS=4 OMP_NUM_THREADS=1
# 可按网络环境替换为其他可信包源
export PIP_INDEX_URL=https://mirrors.huaweicloud.com/repository/pypi/simple/
npu-smi info
python3 -m pip list --format=json > "$WORKSPACE_DIR/packages-base.json"
python3 -m venv --system-site-packages "$Q4_ENV/venv"
source "$Q4_ENV/venv/bin/activate"
python3 -m pip --version
```

如有本地 Git 镜像，可设置 `LOCAL_REPOS_DIR` 指向包含 `verl/`、`FSDPTurbo/`、`vllm/` 和 `vllm-ascend/` 的目录。四仓补丁应用在暂存区，出现四个 `Verified` 后再继续。

```bash
bash "$RECIPE_DIR/setup/install.sh" --source-only
```

**2. 准备独立的构建目录**

构建会写入源码目录。将两份推理补丁重放到独立副本，并对比 Git 树。请保留构建目录，可编辑安装和原生库链接都依赖它。

```bash
(
    set -eo pipefail
    mkdir -p "$BUILD_DIR"
    for repo in vllm vllm-ascend; do
        src="$WORKSPACE_DIR/$repo"
        dst="$BUILD_DIR/$repo"
        tree=$(git -C "$src" write-tree)
        test ! -e "$dst"
        git clone --no-hardlinks --no-checkout "$src" "$dst"
        git -C "$dst" checkout --detach "$(git -C "$src" rev-parse HEAD)"
        git -C "$src" diff --cached --binary --no-ext-diff --no-textconv HEAD |
            git -C "$dst" -c apply.whitespace=nowarn apply --index
        test "$(git -C "$dst" write-tree)" = "$tree"
        git -C "$dst" diff --exit-code --quiet
    done
    dst="$BUILD_DIR/vllm-ascend"
    sub=csrc/third_party/catlass
    ref=$(git -C "$dst" rev-parse ":$sub")
    test "$ref" = 41bf90da655bba3c66d0acd7e00abe33960ecfd6
    if [[ -n "${LOCAL_REPOS_DIR:-}" && -e "$LOCAL_REPOS_DIR/vllm-ascend/$sub/.git" ]]; then
        git clone --no-hardlinks --no-checkout "$LOCAL_REPOS_DIR/vllm-ascend/$sub" "$dst/$sub"
        git -C "$dst/$sub" checkout --detach "$ref"
    else
        git -C "$dst" submodule update --init --recursive -- "$sub"
    fi
    test "$(git -C "$dst/$sub" rev-parse HEAD)" = "$ref"
    test -d "$dst/$sub/include"
)
```

**3. 依次安装 vLLM、vLLM-Ascend、verl、FSDPTurbo**

```bash
# vLLM
python3 -c 'import setuptools, setuptools_scm, setuptools_rust, wheel, packaging, jinja2' ||
    python3 -m pip install 'setuptools>=77,<81' 'setuptools-scm>=8' 'setuptools-rust>=1.9' wheel packaging jinja2
VLLM_TARGET_DEVICE=empty python3 -m pip install --no-build-isolation --no-deps -e "$BUILD_DIR/vllm"
```

```bash
# vLLM-Ascend
(
    set -e
    test "${SOC_VERSION:-}" = ascend950dt_9582 || { echo 'Check the A5 image and SOC_VERSION' >&2; exit 1; }
    export GIT_CONFIG_GLOBAL="$Q4_ENV/git-build.config"
    export PYTHONPATH="$BUILD_DIR/vllm${PYTHONPATH:+:$PYTHONPATH}"
    export VLLM_BATCH_INVARIANT=1 COMPILE_CUSTOM_KERNELS=1
    python3 -c 'import pybind11, cmake' || python3 -m pip install 'cmake>=3.26' pybind11
    python3 -m pip install -v --no-build-isolation --no-deps -e "$BUILD_DIR/vllm-ascend"
    test -d "$BUILD_DIR/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
)
```

```bash
# verl
python3 -m pip install --only-binary=:all: \
    transformers==5.26.0 kernels==0.19.1 numpy==2.5.5 tensorboard==2.22.0
python3 -c 'from transformers.models.qwen4_moe import configuration_qwen4_moe as cfg; print(cfg.__file__)'
python3 "$RECIPE_DIR/setup/runtime.py" deps
python3 -m pip install --no-build-isolation --no-deps -e "$WORKSPACE_DIR/verl"
```

```bash
# FSDPTurbo
python3 -m pip install --no-build-isolation --no-deps -e "$WORKSPACE_DIR/FSDPTurbo"
python3 -m pip install pyarrow==24.0.0
```

**4. 构建 CPU 版 TorchCodec**

实测 ARM64 的 TorchCodec 0.11.0 wheel 依赖 CUDA 库 `libnvrtc.so.13`。使用 FFmpeg 开发包和 TorchCodec v0.10.0 源码进行 CPU 构建。

```bash
(
    set -eo pipefail
    dnf -y --disablerepo='*' --enablerepo='OS,everything,EPOL,update' \
        --setopt=install_weak_deps=False install ffmpeg-devel
    pkg-config --modversion libavcodec libavformat libavfilter libavdevice libavutil libswscale libswresample
    git clone --depth 1 --branch v0.10.0 https://github.com/meta-pytorch/torchcodec.git "$Q4_ENV/torchcodec"
    cd "$Q4_ENV/torchcodec"
    test "$(git rev-parse HEAD)" = 0b261b98080925f2b709712a5491a1e8dd817065
    export TORCH_DEVICE_BACKEND_AUTOLOAD=0 ENABLE_CUDA=OFF BUILD_VERSION=0.10.0
    export TORCHCODEC_DISABLE_COMPILE_WARNING_AS_ERROR=1
    export CMAKE_PREFIX_PATH="$(python3 -c 'import pybind11; print(pybind11.get_cmake_dir())')${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
    export MAX_JOBS=4 CMAKE_BUILD_PARALLEL_LEVEL=4
    python3 -m pip install --no-build-isolation --no-deps -e .
)
```

**5. 完成运行时自检**

先让 [runtime.py](../setup/runtime.py) 从构建副本定位原生扩展，再通过 [env.sh](../setup/env.sh) 加载四仓运行源码。自检确认 NPU 类型、算子和导入路径，并保存 `$WORKSPACE_DIR/environment.json`。

```bash
(
    set -e
    python3 -c 'import pyarrow; from torchcodec.decoders import AudioDecoder, VideoDecoder'
    export PYTHONPATH="$BUILD_DIR/vllm:$BUILD_DIR/vllm-ascend${PYTHONPATH:+:$PYTHONPATH}"
    bash "$RECIPE_DIR/setup/install.sh" --runtime-only
)
export RUN="$RECIPE_DIR/examples/run_qwen4_35b_a3b_fsdp_turbo.sh"
bash "$RUN" --dry-run
```

自检通过后，可按 [启动训练](../README.md#启动训练) 中的 `MODE=exact` 命令启动。手工环境已激活自己的 venv，无需执行 RL 镜像专用的 `activate.sh`。再次进入时请恢复各目录变量、加载 CANN 和 ATB，并执行 `source "$Q4_ENV/venv/bin/activate"`。

</details>

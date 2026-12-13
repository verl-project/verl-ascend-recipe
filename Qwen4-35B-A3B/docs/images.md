# Qwen4-35B-A3B 基础镜像

## 选择并拉取 openEuler 基础镜像

按服务器的 NPU 型号选择 **A5 或 A3**，只需执行对应的一组命令。两个标签都提供 `linux/arm64` 和 `linux/amd64` 镜像，Docker 默认按宿主机的 CPU 架构选择。

### A5

```bash
IMAGE=quay.io/ascend/vllm-ascend:qwen4-35b-a3b-a5-openeuler
docker pull "$IMAGE"
```

### A3

```bash
IMAGE=quay.io/ascend/vllm-ascend:qwen4-35b-a3b-a3-openeuler
docker pull "$IMAGE"
```

### 核对镜像版本

拉取后，在同一个终端检查本地镜像的架构和摘要。

```bash
docker image inspect "$IMAGE" --format '{{.Os}}/{{.Architecture}} {{json .RepoDigests}}'
```

下表记录了 2026 年 12 月 12 日在 Quay 核验的多架构索引摘要。单个架构的 manifest 摘要与索引摘要不同。需要固定版本时，将下表的完整摘要（含 `sha256:` 前缀）填入 `docker pull quay.io/ascend/vllm-ascend@<摘要>`。

| NPU | Quay 标签 | 多架构索引摘要 |
| --- | --- | --- |
| A5 | [qwen4-35b-a3b-a5-openeuler](https://quay.io/api/v1/repository/ascend/vllm-ascend/tag/?specificTag=qwen4-35b-a3b-a5-openeuler&onlyActiveTags=true) | `sha256:942b9d0f23ada4758f4fc2687c4684c72493d70c9872ab9d40013f32fce3410d` |
| A3 | [qwen4-35b-a3b-a3-openeuler](https://quay.io/api/v1/repository/ascend/vllm-ascend/tag/?specificTag=qwen4-35b-a3b-a3-openeuler&onlyActiveTags=true) | `sha256:cafa8e559367fcee1ff0878ef80cc7da8064e259f8e8c998a27c3e94d23fadb8` |

## 镜像里的依赖

以下版本取自上述两个索引下 ARM64 和 AMD64 镜像的 `/usr/share/vllm-ascend/build-info.json`。两种 CPU 架构的下列版本一致。

| 组件 | A5 | A3 |
| --- | --- | --- |
| CANN | `9.3.0.P253` | `9.3.0.P253` |
| torch | `2.10.0+cpu` | `2.10.0+cpu` |
| torch-npu | `2.10.0.post7` | `2.10.0.post7` |
| triton-ascend | `3.6.0.post2` | `3.6.0.post2` |
| flash-linear-attention-npu | `a5 26.11.0.dev20261126+7b0b1b7` | `a3 26.11.0.dev20261126+7b0b1b7` |
| flash-attn-npu | `0.6.0` | `0.6.0` |
| vLLM 构建提交 | `65ada0c40e18d1100deee9c3deb351326a309e82` | `65ada0c40e18d1100deee9c3deb351326a309e82` |
| vLLM-Ascend 构建提交 | `eadb9030c7d11b2ad50654e61cae6c85654896fb` | `cd01a021ee96abd89e06bfe58bddcbef0c535049` |

镜像构建脚本通过 `tools/image_versions/commands.json` 调用 `probes/python_package_version.py triton-ascend` 读取包元数据。进入容器后，可用相同口径核对当前环境。

```bash
cat /usr/share/vllm-ascend/build-info.json
python3 - <<'PY'
from importlib.metadata import version
for name in ("torch", "torch-npu", "triton-ascend", "transformers", "ray", "vllm", "vllm-ascend"):
    print(name, version(name))
PY
```

核验的 A5 ARM64 manifest 为 `sha256:9010b2d28bdf9bf4fc9cf6c9e070560ba614f0dcc525609be190973696154b2d`。表中 vLLM-Ascend 的提交对应镜像构建时的代码。本次 A5 训练重新编译了 [版本清单](../REQUIRED_VERL.txt) 中的 vLLM 与 vLLM-Ascend 补丁树。

## 启动容器

在包含 `Qwen4-35B-A3B` 的仓库根目录执行。先按上文设置 `IMAGE`，将 `INPUT_DIR` 改为实际目录。以下示例使用 Bash，假设已分配空闲设备 0–7。仓库和输入只读挂载，工作目录可写。

```bash
INPUT_DIR=/path/to/inputs
WORK_DIR="$HOME/q4-work"
mkdir -p "$WORK_DIR"
mounts=(-v "$PWD:/recipe:ro" -v "$INPUT_DIR:/inputs:ro" -v "$WORK_DIR:/work")
```

**A5 手动映射。** 实测使用专用的 Ascend 950DT 节点，Docker 采用 host 网络、host IPC 和特权模式。下面保留设备和驱动相关挂载，将本机数据路径统一为上面的三个目录。特权模式允许访问宿主机设备，只在允许此配置的可信节点上使用。host IPC 共享宿主机的 `/dev/shm`，请用 `df -h /dev/shm` 确认可用空间。

```bash
(
    set -e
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
    docker run -dit --name qwen4-grpo-a5 --restart unless-stopped \
        --net=host --shm-size 720g --privileged --ipc=host \
        "${devices[@]}" "${driver[@]}" "${mounts[@]}" \
        -e LD_LIBRARY_PATH="/usr/lib64:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:/usr/lib/aarch64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
        --entrypoint /bin/bash "$IMAGE"
)
docker exec -it qwen4-grpo-a5 bash
```

实测节点的 `libummu.so.1` 指向 `libummu.so.1.0.4`。挂载时应带上宿主机实际的链接和目标文件。上例会跳过缺失的可选路径，防止 Docker 把不存在的库路径创建成目录。

**Ascend Docker Runtime 方案。** 已配置该 runtime 的节点也可选择下面的设备注入方式。A3 按逻辑设备编号分配。这条路径和 A3 端到端训练尚未在本次实验中验证。

```bash
devices=()
if [[ "$IMAGE" == *-a5-* ]]; then
    devices+=(--device /dev/ummu --device /dev/uburma)
    devices+=(-v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool:ro)
fi
docker run -it --runtime=ascend --shm-size=128g \
    -e ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 "${devices[@]}" \
    "${mounts[@]}" "$IMAGE" bash
```

## A5 安装步骤

下列命令将实测过程整理为可分段执行的 Bash 示例。使用同一个 A5 容器和新的工作目录。需要访问 GitHub、GitCode、Python 包源和 openEuler 软件源。受限网络可以使用已有 Git 镜像和组织批准的代理或 CA 证书。每一段成功后再继续。

### 初始化环境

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

再次进入同一容器时，重新设置路径、加载 CANN/ATB 并激活已有 venv 即可。保留 `BUILD_DIR`、`WORKSPACE_DIR` 和容器内的 `Q4_ENV`。可编辑安装和运行时链接都依赖这些路径。

### 准备源码与构建副本

实测使用 `LOCAL_REPOS_DIR` 下的本地 Git 仓库获取固定提交。该目录需包含 `verl/`、`FSDPTurbo/`、`vllm/` 和 `vllm-ascend/`，可另行挂载到容器。没有本地镜像时，留空即可使用[版本清单](../REQUIRED_VERL.txt) 中的远端。

```bash
# 可选：export LOCAL_REPOS_DIR=/path/to/local-repos
bash "$RECIPE_DIR/install.sh" --source-only
```

脚本先检查全部补丁再应用，打印四个 `Verified` 结果。补丁保存在 Git 暂存区。训练与构建使用两份独立目录，避免 [runtime.py](../runtime.py) 把链接的源和目标解析为同一路径。为兼容浅克隆，下面在构建副本上重放暂存区差异，并检查两份 Git 树完全一致。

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

### 按顺序安装四仓

1. **vLLM。** 使用镜像内的 torch 和编译工具，设置 `VLLM_TARGET_DEVICE=empty`。通过 `--no-build-isolation` 和 `--no-deps` 避免构建隔离环境重新解析其他平台的 torch。

```bash
python3 -c 'import setuptools, setuptools_scm, setuptools_rust, wheel, packaging, jinja2' ||
    python3 -m pip install 'setuptools>=77,<81' 'setuptools-scm>=8' 'setuptools-rust>=1.9' wheel packaging jinja2
VLLM_TARGET_DEVICE=empty python3 -m pip install --no-build-isolation --no-deps -e "$BUILD_DIR/vllm"
```

2. **vLLM-Ascend。** 在 A5 镜像内检查 `SOC_VERSION`，编译自定义算子和 `vllm_ascend_C`。本次 950DT 的值是 `ascend950dt_9582`。构建时开启 `VLLM_BATCH_INVARIANT`，训练时 [env.sh](../env.sh) 将它设为 0。构建阶段的 Git 配置仅作用于独立文件。如果下载构建依赖时发生 TLS 证书错误，请检查代理和 CA 配置，避免关闭全局证书校验。

```bash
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

3. **verl。** 先安装 Qwen4 MoE 所需的 Transformers 及本次配套依赖，再执行 `runtime.py deps`。这一步会把当时已安装的 torch、torch-npu、triton-ascend、Transformers、NumPy 等写入 `image-constraints.txt`。如果先执行它，原始镜像中的 Transformers 5.19.0 也会被保留。

```bash
python3 -m pip install --only-binary=:all: \
    transformers==5.26.0 kernels==0.19.1 numpy==2.5.5 tensorboard==2.22.0
python3 -c 'from transformers.models.qwen4_moe import configuration_qwen4_moe as cfg; print(cfg.__file__)'
python3 "$RECIPE_DIR/runtime.py" deps
python3 -m pip install --no-build-isolation --no-deps -e "$WORKSPACE_DIR/verl"
```

4. **FSDPTurbo 和 PyArrow。** 保留镜像提供的 Ascend GDN 算子包及 triton-ascend。

```bash
python3 -m pip install --no-build-isolation --no-deps -e "$WORKSPACE_DIR/FSDPTurbo"
python3 -m pip install pyarrow==24.0.0
```

### 编译 TorchCodec CPU 版

实测使用 openEuler 24.03 LTS SP4、FFmpeg 6.1.1 和 Python 3.12.13。从 PyPI 镜像取得的 ARM64 `torchcodec==0.11.0` wheel 导入时依赖 `libnvrtc.so.13`。在 openEuler 中安装 FFmpeg 开发包，再用 torch 2.10.0 编译 [TorchCodec v0.10.0](https://github.com/meta-pytorch/torchcodec/tree/0b261b98080925f2b709712a5491a1e8dd817065)。下列命令直接构建 CPU 版，避免安装已知无法加载的 wheel。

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

### 运行时自检

在加载 `env.sh` 前执行下面的命令。用两个构建目录定位新编译的库，再由 `--runtime-only` 将它们链接到运行目录并验证实际导入路径。未设置 `TEXTGR_SO` 和 `TEXTGR_SOURCE_ROOT` 时使用本仓的 Python 分块实现。

```bash
(
    set -eo pipefail
    python3 - <<'PY'
import io
import wave
from importlib.metadata import version
from torchcodec.decoders import AudioDecoder, VideoDecoder

for name in ("torch", "torch-npu", "triton-ascend", "transformers", "pyarrow", "torchcodec"):
    print(name, version(name))
buf = io.BytesIO()
with wave.open(buf, "wb") as wav:
    wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
    wav.writeframes(bytes(3200))
samples = AudioDecoder(buf.getvalue()).get_all_samples()
assert samples.sample_rate == 16000 and tuple(samples.data.shape) == (1, 1600)
PY
    export PYTHONPATH="$BUILD_DIR/vllm:$BUILD_DIR/vllm-ascend${PYTHONPATH:+:$PYTHONPATH}"
    bash "$RECIPE_DIR/install.sh" --runtime-only
)
```

确认输出中有 `Verified imports on A5`。对照 `$WORKSPACE_DIR/environment.json` 检查解释器、四仓 Git 树、设备类型和 TextGR 文件。另用 `python3 -m pip check` 查看依赖声明冲突。在已装有 pytest 的环境中，可运行 `python3 -m pytest -q -p no:cacheprovider "$RECIPE_DIR/test_recipe.py"` 检查跨仓导入、Hydra 参数、分块和证据统计。自检成功后回到 [README 的权重与数据准备步骤](../README.md#3-准备权重与数据)。

## 版本差异与排查

- **缺少 `qwen4_moe`。** 本次镜像内 Transformers 5.19.0 和另查的 5.23.0 wheel 仅包含 `qwen4_exp` 相关配置，5.26.0 才在本次候选版本中提供所需模块。先确认 `python3 -m pip --version` 指向新 venv，再检查模块路径。
- **依赖声明冲突。** 实测环境的 `pip check` 有非零返回。Transformers 5.26.0 超出四仓的部分约束，NumPy 2.5.5 与 triton-ascend 3.6.0.post2 声明的 NumPy 1.26.4 等约束冲突。此组合在本次 A5 配置完成了 197 步，其他模型、设备和版本需要独立验证。避免直接执行无约束的依赖升级。
- **Triton 被降级。** verl 基线的 `requirements-npu.txt` 固定了 `triton-ascend==3.2.2`。`runtime.py deps` 跳过该项并保留当前版本。若手动安装了原始依赖，确认安装前的 `packages-base.json` 记录为 3.6.0.post2 后，在独立 venv 内执行 `python3 -m pip install --force-reinstall --no-deps triton-ascend==3.6.0.post2`，再检查 `python3 -c 'import triton; print(triton.__file__)'`。
- **加载到镜像旧包。** 检查 `runtime.py prepare` 打印的两个原生库来源以及 `runtime.py verify` 打印的四个 Python 源码路径。前者应指向 `BUILD_DIR`，后者应指向 `WORKSPACE_DIR`。切换构建副本后，请在新工作目录重建链接。

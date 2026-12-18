# 在 Ascend 950DT 上构建并运行 Qwen4 RL 镜像

## 构建镜像

在仓库根目录执行。`BASE_IMAGE` 指向已有的 ARM64 openEuler 24.03 训练开发镜像，建议指定不可变摘要。需预装 Python 3.12、PyTorch 2.13.0+cpu、torch-npu 2.13.0.post1、Transformers 5.26.0、CANN、ATB、Git、编译工具链、四仓构建依赖和[运行时依赖](https://github.com/wangx700/Transmission-Transfer-Station/blob/de55b41d1870774f9a89194effb334d1b15c815e/模型档案/qwen4/train-inference-consistency/grpo-tools/check_environment.py)。本地输出标签仅用于本次构建。

```bash
cd Qwen4-35B-A3B || exit 1
export IMAGE=verl-ascend-recipe:qwen4_35b_a3b-950-openeuler24.03-rl-alignment
DOCKER_BUILDKIT=1 docker build \
    -f docker/Dockerfile.qwen4_35b_a3b.950.openeuler24.03.rl \
    --build-arg BASE_IMAGE="${BASE_IMAGE:?set BASE_IMAGE}" \
    --build-arg MAX_JOBS=6 \
    --build-arg CARGO_BUILD_JOBS=4 \
    -t "$IMAGE" .
```

[Dockerfile](Dockerfile.qwen4_35b_a3b.950.openeuler24.03.rl) 按[版本清单](../REQUIRED_VERL.txt) 从 GitHub 和 GitCode 获取基线，应用 [patch/](../patch/) 中的四份补丁。逐仓核对补丁后的 Git 树，通过后依次安装 vLLM、vLLM-Ascend、verl 和 FSDPTurbo，并编译 TextGR 分块扩展。MindSpeed-Ops 仅导入 Python 源码。

## 启动容器

下例适用于允许特权容器及共享宿主网络和 IPC 的独占节点。确认设备空闲后，沿用上一步的 `IMAGE`，将模型和数据放入只读输入目录，输出目录选择本地磁盘。

```bash
INPUT_DIR=/path/to/inputs
# 按实际挂载点选择本地磁盘。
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
    docker run -dit --name wx-qwen4-rl-950 \
        --net=host --privileged --ipc=host \
        "${devices[@]}" "${driver[@]}" \
        -v "$INPUT_DIR:/inputs:ro" -v "$OUTPUT_DIR:/opt/qwen4/runs" \
        -e LD_LIBRARY_PATH="/usr/lib64:/usr/local/Ascend/driver/lib64/driver:/usr/local/Ascend/driver/lib64/common:/usr/lib/aarch64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
        --entrypoint /bin/bash "$IMAGE"
)
docker exec -it wx-qwen4-rl-950 bash
```

## 检查环境与启动训练

在容器内执行，随后使用 `/inputs` 下的模型和数据。

```bash
cd /opt/qwen4/recipe
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1
source "$SRC/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/bin/set_env.bash"
python3 - <<'PY'
from importlib import import_module
from pathlib import Path
import os

for name, project in (("verl", "verl"), ("fsdp_turbo", "FSDPTurbo"),
                      ("vllm", "vllm"), ("vllm_ascend", "vllm-ascend")):
    module = import_module(f"{name}.qwen4_alignment")
    source = Path(module.__file__).resolve()
    if not source.is_relative_to(Path(os.environ["SRC"]) / project):
        raise RuntimeError(f"Unexpected source for {name} at {source}")
    print(name, source)
from vllm.qwen4_alignment import state
from vllm_ascend.qwen4_alignment import state as backend
assert state.scheduler_spans is backend.scheduler_spans
for name in ("fsdp_turbo", "vllm_ascend"):
    print(import_module(f"{name}.qwen4_alignment.q4_textgr_chunks").forward)
PY
```

检查通过后从 [准备 DAPO](../README.md#准备-dapo) 继续。请将 `OUT` 指向`/opt/qwen4/runs`下的新子目录，保留逐步日志和一致性证据。

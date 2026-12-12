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

如果容器经过二次安装，优先记录当前解释器读取的版本。补装训练依赖时，安装脚本跳过 verl 基线的 `triton-ascend==3.2.2`，保留容器的 Triton、NumPy、TileLang 等组件。若出现依赖冲突，请先核对 `image-constraints.txt` 和 pip 输出，避免直接覆盖镜像的 NPU 软件栈。

vLLM-Ascend 的镜像构建提交与 [Python 补丁基线](../REQUIRED_VERL.txt) 不同。安装时会检查设备类型、扩展和算子注册，仍需在对应设备上实际执行训练和数值检查。

## 可选方式：按 verl 依赖安装后手动恢复 Triton

如果已有按 verl 原始依赖安装的流程，可以单独恢复容器版本。下面的操作与自动补装二选一。请从新工作目录开始，在已加载 CANN 和 ATB 的基础容器中执行。先读出原始版本，再创建独立环境。先确认所用软件源能提供目标架构的 wheel。

```bash
(
    set -e
    TRITON_VERSION=$(python3 -c 'from importlib.metadata import version; print(version("triton-ascend"))')
    bash "$RECIPE_DIR/install.sh" --source-only
    python3 -m venv --system-site-packages "$WORKSPACE_DIR/venv"
    source "$WORKSPACE_DIR/venv/bin/activate"
    python3 -m pip install -r "$WORKSPACE_DIR/verl/requirements-npu.txt"
    python3 -m pip install --no-deps --force-reinstall "triton-ascend==$TRITON_VERSION"
    python3 - "$TRITON_VERSION" <<'PY'
import sys
from importlib.metadata import version
import triton
actual = version("triton-ascend")
print("triton-ascend", actual, triton.__file__)
if actual != sys.argv[1]:
    raise SystemExit("Triton version mismatch")
PY
    bash "$RECIPE_DIR/install.sh" --runtime-only
) && source "$WORKSPACE_DIR/venv/bin/activate"
```

如果原始依赖中的旧包无法安装，或引入了额外的 torch、NumPy 等版本，在新的工作目录使用[自动补装流程](../README.md)。手动覆盖只恢复 triton-ascend，其他依赖仍要核对。

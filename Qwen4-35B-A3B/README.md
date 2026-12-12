# Qwen4-35B-A3B 在 Ascend 上的 GRPO 训练

使用 verl 编排 GRPO，FSDPTurbo 负责 actor 和 reference，vLLM 与 vLLM-Ascend 负责 rollout。示例基于 `qwen4-rl-6645`，面向含 PLE 的 `qwen4_moe` 文本训练，默认单机 8 个可见 NPU 逻辑设备。

[四仓技术说明](docs/patches.md) · [镜像与依赖](docs/images.md) · [训推一致性检查](docs/zero_mismatch.md) · [性能统计](docs/performance.md)

**验证范围**　已核对四仓补丁、Git 树和 CPU 测试。并行配置源自 A5，A3 提供镜像与部署入口。两个平台均需在目标设备上验证原生扩展、TextGR 和端到端训练。

## Required `verl` version

在 verl 基线 `a36088ec1cc5d5d7c5752876ce67df1a54da1adb` 上应用 [verl.patch](patch/verl.patch)，并配套使用下表的三份补丁。四仓基线和打补丁后的 Git 树均由 [REQUIRED_VERL.txt](REQUIRED_VERL.txt) 锁定。根目录的 `install_verl.sh` 只安装 verl 基线，完整部署请使用本目录的 [install.sh](install.sh)。

| 仓库 | 补丁基线 | 累计补丁 | 6645 原始快照 |
| --- | --- | --- | --- |
| verl | `a36088ec1c` | [verl.patch](patch/verl.patch) | [a7245f1](https://github.com/xssty123/verl-ascend-recipe/commit/a7245f1b00dd3b1dcb54e6b72a8cae7947767fff) |
| FSDPTurbo | `2c8a74732a` | [fsdp_turbo.patch](patch/fsdp_turbo.patch) | [a9c1f2f](https://github.com/xssty123/verl-ascend-recipe/commit/a9c1f2f2d3a197aac066d98b4f1a844c7e8a1aa3) |
| vLLM | `65ada0c40e` | [vllm.patch](patch/vllm.patch) | [7fb9e6c](https://github.com/xssty123/verl-ascend-recipe/commit/7fb9e6cdcdcef4dcc9460c3dc272f8297563006d) |
| vLLM-Ascend | `ba13f3affd` | [vllm_ascend.patch](patch/vllm_ascend.patch) | [4194a38](https://github.com/xssty123/verl-ascend-recipe/commit/4194a381feec5d1a3f07b24c55560a5c32fe5274) |

原始快照用于追溯改动来源。这里的补丁已统一模块命名和代码格式，安装时请从表中的基线开始。旧工作目录中的模块名和 Git 树会与当前版本不匹配，请新建工作目录。

[单机启动脚本](examples/run_qwen4_35b_a3b_fsdp_turbo.sh)通过 [env.sh](env.sh) 同时加载四仓源码。训练和推理会共用部分算子与布局代码，具体调用关系见[四仓技术说明](docs/patches.md)。

## 1. 选择镜像并启动容器

按设备选择一个镜像。两者均提供 `linux/arm64` 和 `linux/amd64`。见[拉取命令、镜像摘要和依赖表](docs/images.md)。

```bash
# A5
IMAGE=quay.io/ascend/vllm-ascend:qwen4-35b-a3b-a5-openeuler
# A3 使用下一行替换上面的赋值
# IMAGE=quay.io/ascend/vllm-ascend:qwen4-35b-a3b-a3-openeuler
docker pull "$IMAGE"
```

两款镜像的构建记录均为 CANN `9.3.0.P253`、torch `2.10.0+cpu`、torch-npu `2.10.0.post7`、triton-ascend `3.6.0.post2`。以容器实际安装版本为准。安装脚本保留现有 NPU 软件栈，复用镜像编译的 vLLM 和 vLLM-Ascend 原生扩展。

以下示例在包含本目录的仓库根目录执行，假设宿主机已配置 Ascend Docker Runtime，已分配空闲设备 0–7。将 `INPUT_DIR` 改为存放模型和数据的路径。按机器配置调整共享内存大小。A3 需按逻辑设备编号分配，A5 950DT 还要映射 UB 设备。

```bash
INPUT_DIR=/path/to/inputs
mkdir -p "$HOME/q4-work"
devices=()
if [[ "$IMAGE" == *-a5-* ]]; then
    devices+=(--device /dev/ummu --device /dev/uburma)
    devices+=(-v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool:ro)
fi
docker run -it --rm --runtime=ascend --shm-size=128g \
    -e ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 "${devices[@]}" \
    -v "$PWD:/recipe:ro" -v "$INPUT_DIR:/inputs:ro" \
    -v "$HOME/q4-work:/work" "$IMAGE" bash
```

## 2. 安装与自检

以下命令在容器内执行。先按镜像实际安装目录加载 CANN 和 ATB。工作目录路径应简短且不含空格。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
ir=/usr/local/Ascend/cann-9.3.0/share/info/ascendnpu-ir/bin/set_env.sh
if [[ -f "$ir" ]]; then source "$ir"; fi
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1
export LD_LIBRARY_PATH="/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
npu-smi info
export RECIPE_DIR=/recipe/Qwen4-35B-A3B
export WORKSPACE_DIR=/work/q4-6645
```

### 选择 TextGR 实现

默认使用[本目录的 Python 参考实现](ops/q4_textgr_chunks.py)，在序列维以 128 行分块调用 CANN TextGatedResidual。它依赖容器提供 `cann_ops_transformer` 的前向和反向算子。CPU 测试仅覆盖分块和返回值拼接，尚未验证与原生扩展的数值和性能等价性。

复用已有原生实现时，在运行安装脚本前设置下列变量之一。应只加载可信且与当前 Python、PyTorch、CANN 和硬件匹配的文件。本目录不分发原生源码或二进制。

- `TEXTGR_SO` 指向已有 `q4_textgr_chunks.so` 的绝对路径。
- `TEXTGR_SOURCE_ROOT` 指向独立可写目录，包含 `scripts/build_textgr_chunks.py` 和 `scripts/q4_textgr_chunks.cpp`。安装脚本会在该目录下构建 `runtime/q4_textgr_chunks/q4_textgr_chunks.so`。

### 安装四仓

基础推理镜像可用独立虚拟环境补装 verl 训练依赖，沿用镜像的系统包。已有训练依赖时，可直接运行 `bash "$RECIPE_DIR/install.sh"`，默认不调用 pip。

```bash
python3 -m venv --system-site-packages "$WORKSPACE_DIR/venv"
source "$WORKSPACE_DIR/venv/bin/activate"
INSTALL_TRAINING_DEPS=1 bash "$RECIPE_DIR/install.sh"
```

也可以按 [verl 原始依赖安装后手动恢复 triton-ascend](docs/images.md#可选方式按-verl-依赖安装后手动恢复-triton)。两种方式任选一种。

脚本会检查所有补丁再应用，核对 Git 树，在工作目录内链接镜像产物，并检查实际导入路径、硬件类型和算子注册。成功后把运行环境写入 `$WORKSPACE_DIR/environment.json`。请在相同容器和解释器下启动训练。不要在安装前加载本目录的 `env.sh`。

- 已有本地 Git 镜像时，设置 `LOCAL_REPOS_DIR`，其下应有 `verl/`、`FSDPTurbo/`、`vllm/` 和 `vllm-ascend/`，包含表中基线。
- 只检查源码可用 `bash "$RECIPE_DIR/install.sh" --source-only`，无需 NPU。之后在目标环境用 `--runtime-only` 补做运行时安装与自检。脚本拒绝覆盖已有源码目录。
- 如需在 CPU 上检查启动参数和证据统计，可在源码准备后，用装有 torch、pytest、hydra-core 的 Python 执行 `python3 -m pytest -q "$RECIPE_DIR/test_recipe.py"`。

## 3. 准备权重与数据

准备可信的完整 checkpoint，包括配置、tokenizer、processor、模型代码及 PLE 权重。启动脚本开启 `trust_remote_code`，检查 `model_type=qwen4_moe` 和非空的 `text_config.ple_layer_ids`。actor 与 rollout 共用初始权重。

示例使用预处理后的 DAPO-Math-17K 和 AIME 2025。verl 可读取 JSONL 或 Parquet。每条记录需包含消息列表 `prompt`、`data_source` 和 `reward_model.ground_truth`。若原始 DAPO 只有 `label`，先将它转为字符串并填入 `ground_truth`。数学规则评分可使用 `math_dapo` 或以 `aime` 开头的数据源名。

```json
{"prompt":[{"role":"user","content":"Compute 2+3 and put the answer in a box."}],"data_source":"math_dapo","reward_model":{"style":"rule","ground_truth":"5"},"extra_info":{"index":0}}
```

## 4. 启动训练

默认 actor 和 reference 均为 FSDP=8、EP=8、PLE VP=8、CP=1。rollout 为 TP=4、PP=1。每步 16 条 prompt，每条采样 5 个回答，prompt 和 response 上限分别为 1024 和 2048 tokens。使用 GRPO 和 actor KL loss，系数为 0.01。

```bash
export MODEL_PATH=/inputs/Qwen4-35B-A3B
export TRAIN_FILE=/inputs/dapo-math-17k/train.jsonl
export TEST_FILE=/inputs/AIME2025/test.parquet
export RUN="$RECIPE_DIR/examples/run_qwen4_35b_a3b_fsdp_turbo.sh"
bash "$RUN" --dry-run
# 确认设备空闲、路径和参数正确后，先跑一步
TOTAL_TRAINING_STEPS=1 bash "$RUN"
```

`--dry-run` 只检查路径、模型配置并打印命令。正式运行会启动本地 Ray，默认训练 10 步，关闭验证、保存 checkpoint 和 profiling。验证集路径仍需可读。需要周期验证时可用以下命令。

```bash
TOTAL_TRAINING_STEPS=200 bash "$RUN" trainer.val_before_train=True trainer.test_freq=10
```

每次运行都会在 `$WORKSPACE_DIR/runs/` 下创建独立目录，保存启动脚本、解析后的命令、环境记录和实时日志。进一步检查请参阅[训推一致性](docs/zero_mismatch.md)与[耗时和吞吐统计](docs/performance.md)。

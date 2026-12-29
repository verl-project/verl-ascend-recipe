# SPDX-License-Identifier: Apache-2.0
# Build context: Qwen4-35B-A3B/. Pin the ARM64 manifest of
# quay.io/ascend/vllm-ascend:qwen4-35b-a3b-a5-openeuler.
FROM quay.io/ascend/vllm-ascend@sha256:9010b2d28bdf9bf4fc9cf6c9e070560ba614f0dcc525609be190973696154b2d

SHELL ["/bin/bash", "-e", "-o", "pipefail", "-c"]
ARG PIP_INDEX_URL=https://mirrors.huaweicloud.com/repository/pypi/simple/
ARG GITHUB_BASE=https://github.com
ARG MAX_JOBS=6
ARG CARGO_BUILD_JOBS=4

ENV WORKSPACE_DIR=/opt/qwen4 \
    RECIPE_DIR=/opt/qwen4/recipe \
    BUILD_DIR=/opt/qwen4/build \
    SOC_VERSION=ascend950dt_9582 \
    OMP_NUM_THREADS=1
WORKDIR /opt/qwen4

# Keep the base image's CANN, torch, torch-npu, triton-ascend and Ascend FLA.
RUN test "$(uname -m)" = aarch64 && [[ "$MAX_JOBS" =~ ^[1-9][0-9]*$ ]] && \
    python3 -m venv --system-site-packages "$WORKSPACE_DIR/venv" && \
    printf '%s\n' \
        'if [[ ${1:-} != --cann-ready ]]; then' \
        '    source /usr/local/Ascend/ascend-toolkit/set_env.sh || return 1' \
        'fi' \
        'if [[ -f /usr/local/Ascend/cann-9.3.0/share/info/ascendnpu-ir/bin/set_env.sh ]]; then' \
        '    source /usr/local/Ascend/cann-9.3.0/share/info/ascendnpu-ir/bin/set_env.sh || return 1' \
        'fi' \
        'source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1 || return 1' \
        'export LD_LIBRARY_PATH="/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"' \
        'source "$WORKSPACE_DIR/venv/bin/activate" || return 1' \
        > "$WORKSPACE_DIR/activate.sh"

# Use the recipe's pins and patch checks. Do not include the host checkout or logs.
COPY REQUIRED_VERL.txt /opt/qwen4/recipe/
COPY patch/*.patch /opt/qwen4/recipe/patch/
RUN <<'BASH'
set -euo pipefail
if [[ "$GITHUB_BASE" != https://github.com ]]; then
    export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0="url.${GITHUB_BASE%/}/.insteadOf" GIT_CONFIG_VALUE_0=https://github.com/
fi
field() {
    awk -F= -v k="$1" '$1==k {print $2; n++} END {exit n!=1}' "$RECIPE_DIR/REQUIRED_VERL.txt"
}
prepare_repo() {
    local name=$1 key=$2 prefix=${2}_ url commit patch tree
    if [[ "$key" == VERL ]]; then prefix=; fi
    url=$(field "${prefix}UPSTREAM")
    commit=$(field "${prefix}COMMIT")
    patch=$(field "${key}_PATCH")
    tree=$(field "${key}_TREE")
    test ! -e "$name"
    git init -q "$name"
    git -C "$name" remote add origin "$url"
    if ! git -C "$name" fetch --no-tags --depth=1 origin "$commit"; then
        git -C "$name" fetch --no-tags origin
    fi
    git -C "$name" checkout --detach "$commit"
    git -C "$name" -c apply.whitespace=nowarn apply --check --index "$RECIPE_DIR/$patch"
    git -C "$name" -c apply.whitespace=nowarn apply --index "$RECIPE_DIR/$patch"
    test "$(git -C "$name" rev-parse HEAD)" = "$commit"
    test "$(git -C "$name" write-tree)" = "$tree"
    git -C "$name" diff --exit-code --quiet --
    echo "Verified $name $tree"
}
prepare_repo verl VERL
prepare_repo FSDPTurbo FSDP_TURBO
prepare_repo vllm VLLM
prepare_repo vllm-ascend VLLM_ASCEND
BASH

# Native builds write into the source tree. Replay the staged patches in separate
# checkouts and keep them at stable paths for editable installs and runtime links.
RUN mkdir -p "$BUILD_DIR"; \
    for repo in vllm vllm-ascend; do \
        src="$WORKSPACE_DIR/$repo"; dst="$BUILD_DIR/$repo"; \
        tree=$(git -C "$src" write-tree); \
        git clone --no-hardlinks --no-checkout "$src" "$dst"; \
        git -C "$dst" checkout --detach "$(git -C "$src" rev-parse HEAD)"; \
        git -C "$src" diff --cached --binary --no-ext-diff --no-textconv HEAD | \
            git -C "$dst" -c apply.whitespace=nowarn apply --index; \
        test "$(git -C "$dst" write-tree)" = "$tree"; \
    done; \
    sub=csrc/third_party/catlass; \
    git -C "$BUILD_DIR/vllm-ascend" submodule update --init -- "$sub"; \
    test "$(git -C "$BUILD_DIR/vllm-ascend/$sub" rev-parse HEAD)" = 41bf90da655bba3c66d0acd7e00abe33960ecfd6

# 1. vLLM, using the image's existing build toolchain and CPU PyTorch.
RUN source ./activate.sh; \
    export VLLM_TARGET_DEVICE=empty CMAKE_BUILD_PARALLEL_LEVEL="$MAX_JOBS"; \
    python3 -c 'import setuptools, setuptools_scm, setuptools_rust, wheel, packaging, jinja2' || \
        python3 -m pip install --no-cache-dir 'setuptools>=77,<81' 'setuptools-scm>=8' 'setuptools-rust>=1.9' wheel packaging jinja2; \
    python3 -m pip install --no-cache-dir --no-build-isolation --no-deps -e "$BUILD_DIR/vllm"

# 2. Rebuild vLLM-Ascend for 950DT. Batch-invariant ops are enabled at build time only.
RUN source ./activate.sh; \
    export GIT_CONFIG_GLOBAL="$BUILD_DIR/git-build.config" PYTHONPATH="$BUILD_DIR/vllm${PYTHONPATH:+:$PYTHONPATH}" \
        CMAKE_BUILD_PARALLEL_LEVEL="$MAX_JOBS" VLLM_BATCH_INVARIANT=1 COMPILE_CUSTOM_KERNELS=1; \
    python3 -c 'import pybind11, cmake' || python3 -m pip install --no-cache-dir 'cmake>=3.26' pybind11; \
    python3 -m pip install --no-cache-dir --no-build-isolation --no-deps -v -e "$BUILD_DIR/vllm-ascend"; \
    test -d "$BUILD_DIR/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"

# 3. Install the qwen4_moe model package before pinning the image stack.
# 4. Install FSDPTurbo without pulling in CUDA Triton. Keep PyArrow at 24.0.0.
RUN source ./activate.sh; \
    export PIP_NO_CACHE_DIR=1; \
    python3 -m pip install --only-binary=:all: \
        transformers==5.26.0 kernels==0.19.1 numpy==2.5.5 tensorboard==2.22.0; \
    printf '%s\n' 'pyarrow==24.0.0' 'tensordict==0.10.0' 'torchdata==0.11.0' \
        'TransferQueue==0.1.12' 'av==18.1.1' > "$WORKSPACE_DIR/training-constraints.txt"

RUN <<'BASH'
set -eo pipefail
source ./activate.sh
export PIP_NO_CACHE_DIR=1
PIP_CONSTRAINT="$WORKSPACE_DIR/training-constraints.txt" python3 - <<'PY'
import json
import subprocess
import sys
from importlib import metadata
from pathlib import Path

if sys.prefix == sys.base_prefix:
    raise RuntimeError("Expected the dedicated RL virtual environment")

record = Path("/usr/share/vllm-ascend/build-info.json")
components = json.loads(record.read_text()).get("components", {}) if record.is_file() else {}
keep = (
    "torch", "torch-npu", "torchvision", "torchaudio", "triton-ascend", "numpy",
    "transformers", "ray", "vllm", "vllm-ascend", "tilelang", "apache-tvm-ffi",
    "flash-attn-npu", "flash-linear-attention-npu-a3", "flash-linear-attention-npu-a5",
)

def check_image():
    for name, key in (("triton-ascend", "triton_ascend"), ("torch", "torch"), ("torch-npu", "framework_pt_adapter")):
        installed = metadata.version(name)
        built = components.get(key, {}).get("version")
        print(f"{name}: installed={installed}, image={built or 'unrecorded'}")
        if built not in (None, "unknown", "not found", installed):
            print(f"Warning: {name} differs from the image. Preserving {installed}.", file=sys.stderr)

check_image()
pins = []
for package in keep:
    try:
        pins.append(f"{package}=={metadata.version(package)}")
    except metadata.PackageNotFoundError:
        continue
# Keep the image's Triton-Ascend and prevent transitive installation of CUDA Triton.
constraints = Path("image-constraints.txt")
constraints.write_text("\n".join([*pins, "triton<0", ""]))
lines = Path("verl/requirements-npu.txt").read_text().splitlines()
requirements = [line for line in lines if line and not line.startswith(("#", "triton-ascend", "tilelang", "numpy"))]
subprocess.run([sys.executable, "-m", "pip", "install", "-c", str(constraints), *requirements], check=True)
check_image()
PY
python3 -m pip install --no-build-isolation --no-deps -e "$WORKSPACE_DIR/verl"
python3 -m pip install --no-build-isolation --no-deps -e "$WORKSPACE_DIR/FSDPTurbo"
python3 -m pip install pyarrow==24.0.0
BASH

# The PyPI ARM64 wheel used in the initial setup required CUDA. Build for CPU.
RUN dnf -y --disablerepo='*' --enablerepo='OS,everything,EPOL,update' \
        --setopt=install_weak_deps=False install ffmpeg-devel && \
    dnf clean all
RUN source ./activate.sh; \
    git clone --depth 1 --branch v0.10.0 "${GITHUB_BASE%/}/meta-pytorch/torchcodec.git" "$WORKSPACE_DIR/torchcodec"; \
    cd "$WORKSPACE_DIR/torchcodec" || exit 1; \
    test "$(git rev-parse HEAD)" = 0b261b98080925f2b709712a5491a1e8dd817065; \
    export TORCH_DEVICE_BACKEND_AUTOLOAD=0 ENABLE_CUDA=OFF BUILD_VERSION=0.10.0 \
        TORCHCODEC_DISABLE_COMPILE_WARNING_AS_ERROR=1; \
    export MAX_JOBS=$((MAX_JOBS < 4 ? MAX_JOBS : 4)); \
    export CMAKE_BUILD_PARALLEL_LEVEL="$MAX_JOBS"; \
    pybind_dir=$(python3 -c 'import pybind11; print(pybind11.get_cmake_dir())'); \
    export CMAKE_PREFIX_PATH="$pybind_dir${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"; \
    python3 -m pip install --no-cache-dir --no-build-isolation --no-deps -e .

# Expose only the generated build artifacts in the patched runtime source trees.
RUN <<'BASH'
set -eo pipefail
source ./activate.sh
shopt -s nullglob
for pkg in vllm vllm_ascend; do
    repo=${pkg/_/-}
    src="$BUILD_DIR/$repo/$pkg"
    dst="$WORKSPACE_DIR/$repo/$pkg"
    files=("$src/_version.py")
    if [[ "$pkg" == vllm_ascend ]]; then
        files+=("$src/_build_info.py" "$src/_cann_ops_custom/vendors")
        compgen -G "$src/vllm_ascend_C*.so" >/dev/null || { echo "Missing vllm_ascend_C" >&2; exit 1; }
    fi
    for file in "${files[@]}" "$src"/*.so; do
        test -e "$file"
        ln -s "$file" "$dst/${file#"$src"/}"
    done
done
python3 -m pip list --format=json > "$WORKSPACE_DIR/packages.json"
BASH

COPY examples/run_qwen4_35b_a3b_fsdp_turbo.sh /opt/qwen4/recipe/examples/
ENV VLLM_BATCH_INVARIANT=0 \
    USE_HUB_KERNELS=0 \
    XDG_CACHE_HOME=/opt/qwen4/cache \
    HF_HOME=/opt/qwen4/cache/hf \
    HF_MODULES_CACHE=/opt/qwen4/cache/modules
WORKDIR /workspace
CMD ["/bin/bash"]

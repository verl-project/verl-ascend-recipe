"""Explicit model.external_lib registration for native DeepSeek-V4 training."""
# ruff: noqa: E402
from vllm_ascend.utils import bootstrap_custom_op_env

bootstrap_custom_op_env()
import vllm_ascend.vllm_ascend_C  # noqa: F401 -- registers Ascend operators
from fsdp_turbo.utils.device import set_accelerator_compatible

set_accelerator_compatible()
import examples.deepseekv4.modeling_deepseek_v4  # noqa: F401 -- registers FSDPTurbo model components

from .modeling import install

install()
